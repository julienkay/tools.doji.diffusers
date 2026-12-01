using Doji.AI.Transformers;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Base class of the pipelines: the models, the steps that several pipelines share, and the memory options.
    /// A pipeline derives from <see cref="DiffusionPipeline{TParameters, TOutput}"/>, which has its typed
    /// <c>Generate</c> and <c>GenerateAsync</c>.
    /// </summary>
    public abstract partial class DiffusionPipeline : IDiffusionPipeline, IDisposable {

        public string ModelId { get; protected set; }
        public virtual PipelineConfig Config { get; protected set; }

        public VaeEncoder VaeEncoder { get; protected set; }
        public VaeDecoder VaeDecoder { get; protected set; }
        public CLIPTokenizer Tokenizer { get; protected set; }
        public TextEncoder TextEncoder { get; protected set; }
        public Scheduler Scheduler { get; protected set; }
        public Unet Unet { get; protected set; }

        public VaeImageProcessor ImageProcessor { get; protected set; }

        public int VaeScaleFactor { get; set; }

        /// <summary>
        /// The factor that scales the latents of the VAE to unit variance.
        /// </summary>
        protected float VaeScalingFactor => VaeDecoder.Config.ScalingFactor ?? 0.18215f;

        internal Ops _ops;

        /// <summary>
        /// The parameters of the current run: a copy of the given parameters with the defaults filled in.
        /// </summary>
        private protected PipelineParameters _parameters;

#pragma warning disable IDE1006 // Naming Styles

        /* Accessors of the parameters of the current run, named like the arguments of diffusers. */

        private protected Text2ImageParameters TextParameters => _parameters as Text2ImageParameters
            ?? throw new InvalidOperationException($"{GetType().Name} has no text-to-image parameters.");

        /// <summary>The prompt of the current run as the tokenizers take it.</summary>
        protected Input prompt => _prompt ??= TextParameters.Prompt.ToInput();
        private Input _prompt;
        protected int height { get => TextParameters.Height.Value; set => TextParameters.Height = value; }
        protected int width { get => TextParameters.Width.Value; set => TextParameters.Width = value; }
        protected int numInferenceSteps { get => _parameters.NumInferenceSteps.Value; set => _parameters.NumInferenceSteps = value; }
        protected float guidanceScale { get => TextParameters.GuidanceScale.Value; set => TextParameters.GuidanceScale = value; }
        /// <summary>The negative prompt of the current run as the tokenizers take it, or null.</summary>
        protected Input negativePrompt => _negativePrompt ??= TextParameters.NegativePrompt.ToInput();
        private Input _negativePrompt;
        protected int numImagesPerPrompt => TextParameters.NumImagesPerPrompt ?? 1;
        protected float eta => TextParameters.Eta ?? 0f;
        protected int? seed { get => _parameters.Seed; set => _parameters.Seed = value; }
        protected System.Random generator { get; set; }
        protected Tensor<float> latents { get; set; }
        protected float guidanceRescale => TextParameters.GuidanceRescale ?? 0f;
        protected PipelineCallback callback => _parameters.Callback;

        /// <summary>The input image of the current run as a tensor, or null.</summary>
        protected Tensor<float> image { get; set; }

        protected int batchSize { get; set; } = 1;

        /// <summary>
        /// Classifier-free guidance runs when the guidance scale is greater than 1.
        /// </summary>
        protected bool doClassifierFreeGuidance => guidanceScale > 1.0f;

#pragma warning restore IDE1006

        /// <summary>
        /// Base constructor for a diffusion pipeline.
        /// To load a pretrained model, use <see cref="FromPretrained(string, BackendType)"/>
        /// </summary>
        public DiffusionPipeline(
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            CLIPTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            BackendType backend,
            VaeEncoder vaeEncoder = null)
        {
            VaeEncoder = vaeEncoder;
            VaeDecoder = vaeDecoder;
            TextEncoder = textEncoder;
            Tokenizer = tokenizer;
            Scheduler = scheduler;
            Unet = unet;

            // share Ops with scheduler
            _ops = Scheduler.Ops = new Ops(backend);
            if (VaeDecoder.Config.BlockOutChannels != null) {
                VaeScaleFactor = 1 << (VaeDecoder.Config.BlockOutChannels.Length - 1);
            } else {
                VaeScaleFactor = 8;
            }
            ImageProcessor = new VaeImageProcessor(vaeScaleFactor: VaeScaleFactor, backend: backend);
        }

        /// <summary>
        /// Create a pipeline reusing the components of the given pipeline.
        /// </summary>
        /// <remarks>
        /// We create new scheduler instance since it shares the Ops Instance with the pipeline.
        /// </remarks>
        internal DiffusionPipeline(DiffusionPipeline pipe)
            : this(pipe.VaeDecoder, pipe.TextEncoder, pipe.Tokenizer, pipe.Scheduler.Copy(), pipe.Unet, pipe._ops.BackendType) {
            ModelId = pipe.ModelId;
            Config = pipe.Config;
            SharesModels = true;
        }

        /// <summary>
        /// Whether the models belong to another pipeline, which disposes them (<c>FromPipe</c> of the auto pipelines).
        /// </summary>
        private protected bool SharesModels { get; }

        private bool _disposed;

        /// <summary>
        /// Starts a run with <paramref name="parameters"/>, a copy that the pipeline owns: fills in
        /// <paramref name="defaults"/>, checks the inputs, and sets up the seed, the batch size and the input image.
        /// </summary>
        private protected void InitGenerate(PipelineParameters parameters, PipelineParameters defaults) {
            _ops.FlushTensors();
            ImageProcessor._ops.FlushTensors();
            _parameters = parameters;
            _parameters.FillFrom(defaults);
            _prompt = null;
            _negativePrompt = null;
            latents = _parameters.Latents;
            CheckInputs();
            InitSeed();
            // A pipeline without a prompt, such as Marigold, has a batch of one.
            batchSize = _parameters is Text2ImageParameters t ? t.Prompt.Count : 1;
            image = (_parameters as IImageParameters)?.Image?.ToTensor(_ops);
        }

        /// <summary>
        /// Checks the parameters of the current run, as diffusers' <c>check_inputs</c>.
        /// </summary>
        protected virtual void CheckInputs() {
            if (_parameters.Latents != null && _parameters.Seed != null) {
                throw new ArgumentException("Both a seed and pre-generated noise has been passed. Please use either one or the other.");
            }
            if (_parameters is not Text2ImageParameters text) {
                return;
            }
            if (text.Prompt.IsEmpty) {
                throw new ArgumentException("Please provide a 'Prompt' to generate images.");
            }
            if (numImagesPerPrompt < 1) {
                throw new ArgumentException($"`NumImagesPerPrompt` must be at least 1 but is {numImagesPerPrompt}.");
            }
            if (text.NegativePrompt.Count > 1 && text.NegativePrompt.Count != text.Prompt.Count) {
                throw new ArgumentException($"`NegativePrompt` has {text.NegativePrompt.Count} prompts, but `Prompt` has {text.Prompt.Count}. " +
                    "Pass one negative prompt, or one for each prompt.");
            }
            if (_parameters is Image2ImageParameters img2img) {
                if (text.Width != null || text.Height != null) {
                    throw new ArgumentException($"{GetType().Name} takes the size of its image. Leave `Width` and `Height` null.");
                }
                if (img2img.Image == null) {
                    throw new ArgumentException($"Please provide an 'Image' to generate images with a {GetType().Name}.");
                }
                if (img2img.Strength < 0.0f || img2img.Strength > 1.0f) {
                    throw new ArgumentException($"The value of strength should be in [0.0, 1.0] but is {img2img.Strength}");
                }
            } else if (text.Height is int h && text.Width is int w && (h % 8 != 0 || w % 8 != 0)) {
                throw new ArgumentException($"`height` and `width` have to be divisible by 8 but are {h} and {w}.");
            }
        }

        /// <summary>
        /// The metadata of the current run. Its parameters are a copy without the tensors and the callback.
        /// </summary>
        private protected Metadata CreateMetadata<TParameters>() where TParameters : PipelineParameters, new() {
            var parameters = new TParameters();
            parameters.FillFrom(_parameters);
            parameters.Latents = null;
            parameters.Callback = null;
            if (parameters is Text2ImageParameters text) {
                text.Prompt = text.Prompt.Snapshot();
                text.NegativePrompt = text.NegativePrompt.Snapshot();
            }
            return new Metadata() {
                Model = ModelId,
                Pipeline = GetType().Name,
                Scheduler = Scheduler?.GetType().Name,
                Parameters = parameters,
            };
        }

        /// <summary>
        /// A tensor with the values of <paramref name="tensor"/> that the caller owns, for an output.
        /// </summary>
        private protected Tensor<float> OwnedCopy(Tensor<float> tensor) {
            Tensor<float> copy = _ops.Copy(tensor);
            _ops.ExecuteCommandBufferAndClear();
            _ops.TakeOwnership(copy);
            return copy;
        }

        /// <summary>
        /// Initializes the <see cref="seed"/> and the random number <see cref="generator"/>.
        /// Either using a user-supplied seed, or generating a radom one.
        /// </summary>
        private void InitSeed() {
            seed ??= new System.Random().Next();
            generator = new(seed.Value);
        }

        /// <summary>
        /// The initial latents of a text-to-image pipeline, as diffusers' <c>prepare_latents</c> makes them:
        /// the given latents or random noise, scaled by the standard deviation the scheduler needs.
        /// </summary>
        protected void PrepareLatents() {
            var shape = new TensorShape(
                batchSize * numImagesPerPrompt,
                Unet.Config.InChannels ?? 4,
                height / VaeScaleFactor,
                width / VaeScaleFactor
            );
            if (latents == null) {
                latents = _ops.RandomNormal(shape, 0, 1, seed.Value);
            } else if (latents.shape != shape) {
                throw new ArgumentException($"Unexpected latents shape, got {latents.shape}, expected {shape}");
            }
            latents = _ops.Mul(Scheduler.InitNoiseSigma, latents);
        }

        /// <summary>
        /// The timesteps of an image-to-image pipeline, as diffusers' <c>get_timesteps</c> computes them:
        /// the last <c>numInferenceSteps * strength</c> steps of the schedule that
        /// <see cref="Scheduler.SetTimesteps(int)"/> made. Also sets the begin index of the scheduler.
        /// </summary>
        /// <returns>The timesteps and the number of denoising steps that remain.</returns>
        protected (float[] timesteps, int numInferenceSteps) GetImg2ImgTimesteps(int numInferenceSteps, float strength) {
            // get the original timestep using init_timestep
            int initTimestep = Math.Min((int)(numInferenceSteps * strength), numInferenceSteps);
            int tStart = Math.Max(numInferenceSteps - initTimestep, 0);
            if (numInferenceSteps - tStart < 1) {
                throw new ArgumentException($"After adjusting the num_inference_steps by strength parameter: {strength}, the number of pipeline " +
                    $"steps is {numInferenceSteps - tStart} which is < 1 and not appropriate for this pipeline.");
            }
            float[] timesteps = Scheduler.Timesteps[(tStart * Scheduler.Order)..];
            Scheduler.SetBeginIndex(tStart * Scheduler.Order);
            return (timesteps, numInferenceSteps - tStart);
        }

        /// <summary>
        /// The initial latents of an image-to-image pipeline, as diffusers' <c>prepare_latents</c> makes them:
        /// the encoded, preprocessed <see cref="image"/> with noise for <paramref name="timestep"/>.
        /// </summary>
        protected async Task<Tensor<float>> PrepareImg2ImgLatentsAsync(float timestep, bool sync) {
            Tensor<float> initLatents = await VaeEncoder.ExecuteAsync(image, sync);
            initLatents = _ops.Mul(initLatents, VaeScalingFactor);

            int numLatents = batchSize * numImagesPerPrompt;
            if (numLatents % initLatents.shape[0] != 0) {
                throw new ArgumentException($"Cannot duplicate `image` of batch size {initLatents.shape[0]} to {numLatents} text prompts.");
            }
            initLatents = _ops.Repeat(initLatents, numLatents / initLatents.shape[0], axis: 0);

            Tensor<float> noise = _ops.RandomNormal(initLatents.shape, 0, 1, seed.Value);
            Tensor<float> timesteps = _ops.NewTensor(new TensorShape(numLatents), ArrayUtils.Full(numLatents, timestep));
            return Scheduler.AddNoise(initLatents, noise, timesteps);
        }

        /// <summary>
        /// The denoising loop of diffusers' Stable Diffusion pipelines. Starts from <see cref="latents"/>
        /// and returns the denoised latents. <paramref name="addTimeIds"/> and the pooled embeddings
        /// are the added conditions of SDXL; leave them null for other models.
        /// </summary>
        private protected async Task<Tensor<float>> DenoiseAsync(
            float[] timesteps,
            Embeddings embeddings,
            bool sync,
            Tensor<float> addTimeIds = null,
            Tensor<float> negativeAddTimeIds = null)
        {
            Tensor<float> promptEmbeds = embeddings.PromptEmbeds;
            Tensor<float> addTextEmbeds = embeddings.PooledPromptEmbeds;
            if (doClassifierFreeGuidance) {
                promptEmbeds = _ops.Concatenate(embeddings.NegativePromptEmbeds, promptEmbeds, axis: 0);
                if (addTextEmbeds != null) {
                    addTextEmbeds = _ops.Concatenate(embeddings.NegativePooledPromptEmbeds, addTextEmbeds, axis: 0);
                }
                if (addTimeIds != null) {
                    addTimeIds = _ops.Concatenate(negativeAddTimeIds, addTimeIds, axis: 0);
                }
            }
            if (addTimeIds != null) {
                addTimeIds = _ops.Repeat(addTimeIds, batchSize * numImagesPerPrompt, axis: 0);
            }

            for (int i = 0; i < timesteps.Length; i++) {
                float t = timesteps[i];

                // expand the latents if we are doing classifier free guidance
                Tensor<float> latentModelInput = doClassifierFreeGuidance ? _ops.Concatenate(latents, latents, axis: 0) : latents;
                latentModelInput = Scheduler.ScaleModelInput(latentModelInput, t);

                // predict the noise residual
                using Tensor timestep = Unet.CreateTimestep(new TensorShape(1), t);
                _ops.ExecuteCommandBufferAndClear();
                var (downResiduals, midResidual) = await ControlNetResidualsAsync(i, timesteps.Length, t, latentModelInput, promptEmbeds, addTextEmbeds, addTimeIds, sync);
                _ops.ExecuteCommandBufferAndClear();
                Tensor<float> noisePred = await Unet.ExecuteAsync(latentModelInput, timestep, promptEmbeds, addTextEmbeds, addTimeIds, sync,
                    downResiduals, midResidual);
                if (downResiduals != null) {
                    _ops.ExecuteCommandBufferAndClear();
                    FreeControlNetResiduals();
                }

                // perform guidance
                if (doClassifierFreeGuidance) {
                    var (noisePredUncond, noisePredText) = _ops.SplitHalf(noisePred, axis: 0);
                    noisePred = _ops.Add(noisePredUncond, _ops.Mul(guidanceScale, _ops.Sub(noisePredText, noisePredUncond)));
                    if (guidanceRescale > 0.0f) {
                        // Based on 3.4. in https://arxiv.org/pdf/2305.08891.pdf
                        noisePred = RescaleNoiseCfg(noisePred, noisePredText, guidanceRescale);
                    }
                }

                // compute the previous noisy sample x_t -> x_t-1
                latents = Scheduler.Step(new Scheduler.StepArgs(noisePred, t, latents, eta, generator: generator)).PrevSample;

                if (callback != null) {
                    _ops.ExecuteCommandBufferAndClear();
                    callback.Invoke(i, t, latents);
                }
            }
            return latents;
        }

        /// <summary>
        /// The residuals that a ControlNet adds to the UNet at step <paramref name="step"/> of
        /// <paramref name="steps"/>, or none. The inputs are those of the UNet at that step.
        /// </summary>
        private protected virtual Task<(IReadOnlyList<Tensor<float>> Down, Tensor<float> Mid)> ControlNetResidualsAsync(
            int step, int steps, float t, Tensor<float> latentModelInput, Tensor<float> promptEmbeds, Tensor<float> addTextEmbeds,
            Tensor<float> addTimeIds, bool sync)
        {
            return Task.FromResult<(IReadOnlyList<Tensor<float>>, Tensor<float>)>((null, null));
        }

        /// <summary>
        /// Frees the residuals of <see cref="ControlNetResidualsAsync"/> after the UNet of the step ran.
        /// </summary>
        private protected virtual void FreeControlNetResiduals() { }

        /// <summary>
        /// Rescales <paramref name="noiseCfg"/> according to <paramref name="guidanceRescale"/>, as diffusers'
        /// <c>rescale_noise_cfg</c> does. Based on Section 3.4 of <see href="https://arxiv.org/pdf/2305.08891.pdf">
        /// Common Diffusion Noise Schedules and Sample Steps are Flawed</see>.
        /// </summary>
        protected Tensor<float> RescaleNoiseCfg(Tensor<float> noiseCfg, Tensor<float> noisePredText, float guidanceRescale) {
            // rescale the results from guidance (fixes overexposure)
            Tensor<float> noisePredRescaled = _ops.Mul(noiseCfg, _ops.Div(Std(noisePredText), Std(noiseCfg)));
            // mix with the original results from guidance by factor guidance_rescale to avoid "plain looking" images
            return _ops.Add(_ops.Mul(guidanceRescale, noisePredRescaled), _ops.Mul(1.0f - guidanceRescale, noiseCfg));
        }

        /// <summary>
        /// The standard deviation over all axes but the batch axis. torch's std is the unbiased estimate;
        /// <see cref="RescaleNoiseCfg"/> only uses the ratio of two of them, so the correction cancels.
        /// </summary>
        private Tensor<float> Std(Tensor<float> x) {
            int[] axes = Enumerable.Range(1, x.shape.rank - 1).ToArray();
            Tensor<float> centered = _ops.Sub(x, _ops.ReduceMean(x, axes));
            return _ops.Sqrt(_ops.ReduceMean(_ops.Mul(centered, centered), axes));
        }

        /// <summary>
        /// Decodes the latents into an image in [0, 1].
        /// </summary>
        protected async Task<Tensor<float>> DecodeAsync(Tensor<float> latents, bool sync) {
            latents = _ops.Div(latents, VaeScalingFactor);
            _ops.ExecuteCommandBufferAndClear();
            Tensor<float> image = await VaeDecoder.ExecuteAsync(latents, sync);
            return ImageProcessor.PostProcess(image);
        }

        /// <summary>
        /// The batch size of a prompt, as diffusers' <c>encode_prompt</c> computes it: 1 for one prompt,
        /// the number of prompts for a batch, or dim 0 of <paramref name="promptEmbeds"/> without a prompt.
        /// </summary>
        protected static int GetBatchSize(Input prompt, Tensor promptEmbeds = null) {
            return prompt switch {
                BatchInput prompts => prompts.Sequence.Count,
                SingleInput => 1,
                null when promptEmbeds != null => promptEmbeds.shape[0],
                null => throw new ArgumentNullException(nameof(prompt)),
                _ => throw new ArgumentException($"Invalid prompt argument {prompt.GetType()}", nameof(prompt)),
            };
        }

        /// <summary>
        /// Each item of the batch <paramref name="repeats"/> times in a row, [a, a, b, b], as diffusers
        /// duplicates the embeddings of each prompt (<c>repeat_interleave</c> on dim 0).
        /// </summary>
        private protected Tensor<float> RepeatPerPrompt(Tensor<float> tensor, int repeats) {
            if (repeats == 1) {
                return tensor;
            }
            // (B, ...) to (B, 1, rest), tile axis 1, back to (B * repeats, ...)
            TensorShape shape = tensor.shape;
            int batch = shape[0];
            Tensor<float> items = _ops.Reshape(tensor, new TensorShape(batch, 1, shape.length / batch));
            TensorShape repeated = shape;
            repeated[0] = batch * repeats;
            return _ops.Reshape(_ops.Repeat(items, repeats, axis: 1), repeated);
        }

        /// <summary>
        /// Copies an output of the last run of <paramref name="textEncoder"/> into a tensor that
        /// <see cref="_ops"/> owns, so the next run of the encoder cannot overwrite or free it.
        /// </summary>
        internal Tensor<float> CopyOwnedOutput(TextEncoder textEncoder, int index) {
            var output = textEncoder.CopyOutput(index) as Tensor<float>;
            _ops.WaveOwnership(output);
            return output;
        }

        /// <summary>
        /// Encodes the prompt into text encoder hidden states, as diffusers' <c>encode_prompt</c> does.
        /// </summary>
        internal Embeddings EncodePrompt(
            Input prompt,
            int numImagesPerPrompt,
            bool doClassifierFreeGuidance,
            Input negativePrompt = null,
            Tensor<float> promptEmbeds = null,
            Tensor<float> negativePromptEmbeds = null,
            Tensor<float> pooledPromptEmbeds = null,
            Tensor<float> negativePooledPromptEmbeds = null)
        {
            return SyncTask.Run(EncodePromptAsync(prompt, numImagesPerPrompt, doClassifierFreeGuidance, negativePrompt,
                promptEmbeds, negativePromptEmbeds, pooledPromptEmbeds, negativePooledPromptEmbeds, sync: true));
        }

        /// <summary>
        /// <c>StableDiffusionPipeline.encode_prompt</c> of diffusers: one CLIP text encoder, no pooled embeddings.
        /// </summary>
        internal virtual async Task<Embeddings> EncodePromptAsync(
            Input prompt,
            int numImagesPerPrompt,
            bool doClassifierFreeGuidance,
            Input negativePrompt = null,
            Tensor<float> promptEmbeds = null,
            Tensor<float> negativePromptEmbeds = null,
            Tensor<float> pooledPromptEmbeds = null,
            Tensor<float> negativePooledPromptEmbeds = null,
            bool sync = false)
        {
            int batchSize = GetBatchSize(prompt, promptEmbeds);

            if (promptEmbeds == null) {
                Tensor<int> textInputIds = TokenizePrompt(Tokenizer, prompt);
                await TextEncoder.ExecuteAsync(textInputIds, sync);
                promptEmbeds = CopyOwnedOutput(TextEncoder, 0);
            }

            // get unconditional embeddings for classifier free guidance
            if (doClassifierFreeGuidance && negativePromptEmbeds == null) {
                BatchInput uncondTokens = GetUncondTokens(prompt, negativePrompt, batchSize);
                Tensor<int> uncondInputIds = Tokenize(Tokenizer, uncondTokens, promptEmbeds.shape[1]);
                await TextEncoder.ExecuteAsync(uncondInputIds, sync);
                negativePromptEmbeds = CopyOwnedOutput(TextEncoder, 0);
            }

            // duplicate text embeddings for each generation per prompt
            promptEmbeds = RepeatPerPrompt(promptEmbeds, numImagesPerPrompt);
            if (doClassifierFreeGuidance) {
                negativePromptEmbeds = RepeatPerPrompt(negativePromptEmbeds, numImagesPerPrompt);
            }

            _ops.ExecuteCommandBufferAndClear();
            return new Embeddings() {
                PromptEmbeds = promptEmbeds,
                NegativePromptEmbeds = negativePromptEmbeds,
            };
        }

        /// <summary>
        /// Tokenizes a prompt to the maximum length of the tokenizer, and warns if that truncates it.
        /// </summary>
        private protected Tensor<int> TokenizePrompt(CLIPTokenizer tokenizer, Input prompt) {
            Tensor<int> ids = Tokenize(tokenizer, prompt, tokenizer.ModelMaxLength);
            int untruncatedLength = tokenizer.Encode(text: prompt, padding: Padding.Longest).InputIds.Count();
            if (untruncatedLength > ids.shape.length) {
                UnityEngine.Debug.LogWarning("A part of your input was truncated because CLIP can only handle sequences up to " +
                    $"{tokenizer.ModelMaxLength} tokens.");
            }
            return ids;
        }

        /// <summary>
        /// Tokenizes text into token ids of shape (batch, <paramref name="maxLength"/>), padded and truncated to that length.
        /// </summary>
        private protected Tensor<int> Tokenize(CLIPTokenizer tokenizer, Input text, int maxLength) {
            int[] ids = tokenizer.Encode(text, padding: Padding.MaxLength, maxLength: maxLength, truncation: Truncation.LongestFirst)
                .InputIds.ToArray();
            return _ops.NewTensor(new TensorShape(ids.Length / maxLength, maxLength), ids);
        }

        /// <summary>
        /// The negative prompts of a batch, as diffusers' <c>encode_prompt</c> builds <c>uncond_tokens</c>.
        /// </summary>
        private protected static BatchInput GetUncondTokens(Input prompt, Input negativePrompt, int batchSize) {
            switch (negativePrompt) {
                case null:
                    return new BatchInput(Enumerable.Repeat("", batchSize).ToList());
                case SingleInput single:
                    return new BatchInput(Enumerable.Repeat(single.Text, batchSize).ToList());
                case BatchInput batch when batch.Sequence.Count != batchSize:
                    throw new ArgumentException($"`negativePrompt`: {negativePrompt} has batch size {batch.Sequence.Count}, " +
                        $"but `prompt`: {prompt} has batch size {batchSize}. Please make sure that passed `negativePrompt` matches " +
                        $"the batch size of `prompt`.");
                case BatchInput batch:
                    return batch;
                default:
                    throw new ArgumentException($"Invalid negative prompt argument {negativePrompt.GetType()}", nameof(negativePrompt));
            }
        }

        /// <summary>
        /// The models of the pipeline.
        /// </summary>
        protected virtual IEnumerable<ModelRunner> Models => new ModelRunner[] { VaeEncoder, VaeDecoder, TextEncoder, Unet }.Where(m => m != null);

        /// <summary>
        /// Keeps one model on the GPU at a time, like diffusers' <c>enable_model_cpu_offload</c>. A model moves to the
        /// GPU when it runs, and frees the GPU memory of the model that ran before it. This lowers the GPU memory a
        /// pipeline needs to about that of its largest model, but each move takes time.
        /// </summary>
        /// <param name="keepInRam">Whether the weights of the models that <c>FromPretrained</c> loaded stay in RAM,
        /// which makes a move faster. Otherwise a model reads them from its file again. A model created from a
        /// <see cref="Model"/> always keeps them in RAM.</param>
        public void EnableModelCpuOffload(bool keepInRam = false) {
            var offload = new ModelOffload();
            foreach (ModelRunner model in Models) {
                model.EnableOffload(offload, keepInRam);
            }
            ConfigureOffload(offload);
        }

        /// <summary>
        /// Sets which models <paramref name="offload"/> keeps on the GPU together.
        /// </summary>
        private protected virtual void ConfigureOffload(ModelOffload offload) { }

        /// <summary>
        /// Computes each attention of the models for a few queries at a time, like diffusers'
        /// <c>enable_attention_slicing</c>, so an attention never holds the scores of all queries. The image is the
        /// same. This lowers the GPU memory of large images, where the attention scores need the most.
        /// </summary>
        /// <param name="maxScoreBytes">The bytes of attention scores to compute at a time.</param>
        public void EnableAttentionSlicing(long maxScoreBytes = Attention.DefaultSliceBytes) {
            foreach (ModelRunner model in Models) {
                model.SliceAttention(maxScoreBytes);
            }
        }

        /// <summary>
        /// Computes each attention of the models in one GPU kernel that keeps the attention scores out of memory, like
        /// flash attention or diffusers' memory-efficient attention backends. The image is the same, apart from
        /// rounding. Attentions the kernel does not support, and other backends than
        /// <see cref="BackendType.GPUCompute"/>, use attention slicing.
        /// </summary>
        public void EnableFlashAttention() {
            foreach (ModelRunner model in Models) {
                model.UseFlashAttention();
            }
        }

        /// <summary>
        /// Streams the weights of each model to the GPU layer by layer while it runs, like diffusers'
        /// <c>enable_sequential_cpu_offload</c>, and keeps one model on the GPU at a time, as
        /// <see cref="EnableModelCpuOffload"/> does. The GPU then holds the weights of a few layers at a time, which
        /// needs the least GPU memory, but each run moves all weights of the model to the GPU again.
        /// </summary>
        /// <param name="keepInRam">Whether the weights of the models that <c>FromPretrained</c> loaded stay in RAM,
        /// which makes a run faster. Otherwise each run reads them from the file. A model created from a
        /// <see cref="Model"/> moves to the GPU as a whole, and always keeps its weights in RAM.</param>
        public void EnableSequentialCpuOffload(bool keepInRam = false) {
            var offload = new ModelOffload();
            foreach (ModelRunner model in Models) {
                model.EnableSequentialOffload(offload, keepInRam);
            }
            ConfigureOffload(offload);
        }

        /// <summary>
        /// Decodes large latents in overlapping tiles, like diffusers' <c>enable_vae_tiling</c>. This lowers the GPU
        /// memory of large images. The tile size is <see cref="VaeDecoder.TileSize"/>.
        /// </summary>
        public void EnableVaeTiling() {
            VaeDecoder.UseTiling = true;
        }

        /// <summary>
        /// Disposes the models, unless they belong to the pipeline that this one was made from, and the scheduler.
        /// The VAE encoder that <c>AutoPipelineForImage2Image.FromPipe</c> loads belongs to the new pipeline.
        /// </summary>
        public virtual void Dispose() {
            if (_disposed) {
                return;
            }
            _disposed = true;
            if (!SharesModels) {
                VaeDecoder?.Dispose();
                TextEncoder?.Dispose();
                Unet?.Dispose();
            }
            VaeEncoder?.Dispose();
            Scheduler?.Dispose();
            ImageProcessor?.Dispose();
            _ops?.Dispose();
        }

        internal struct Embeddings {
            public Tensor<float> PromptEmbeds { get; set; }
            public Tensor<float> NegativePromptEmbeds { get; set; }
            public Tensor<float> PooledPromptEmbeds { get; set; }
            public Tensor<float> NegativePooledPromptEmbeds { get; set; }
        }
    }
}
