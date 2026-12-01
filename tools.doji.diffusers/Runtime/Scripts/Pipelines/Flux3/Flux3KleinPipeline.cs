using Doji.AI.ModelHub;
using Doji.AI.Transformers;
using Doji.Downloads;
using Doji.Gguf;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// FLUX.3 [klein] text-to-image pipeline, for the step-distilled (flow-map) FLUX.3 models.
    /// </summary>
    /// <remarks>
    /// The modular pipeline of diffusers (<c>Flux3DistilledModularPipeline</c>, modular_pipelines/flux3), without the
    /// prompt upsampler and without reference images. Its settings are the defaults of the blocks of diffusers, which
    /// the repository of the model does not store: 16 steps, a static shift of 6.93, the hidden states of layers 4, 8,
    /// ..., 32 of Qwen3-VL, and the prompt padded to a multiple of 80 tokens.
    /// </remarks>
    public class Flux3KleinPipeline : DiffusionPipeline<Text2ImageParameters, ImagePipelineOutput>, IText2ImagePipeline {

        /// <summary>The text encoder layers whose hidden states make the prompt embeddings.</summary>
        public static readonly int[] TextEncoderOutLayers = { 4, 8, 12, 16, 20, 24, 28, 32 };

        /// <summary>The prompt is right-padded to a multiple of this many tokens.</summary>
        public const int PadMultiple = 80;

        /// <summary>The prompt length of the text encoder, diffusers' <c>max_sequence_length</c>.</summary>
        public const int MaxSequenceLength = 8192;

        /// <summary>The shift of the schedule.</summary>
        public const float Shift = 6.93f;

        /// <summary>The scale of the height and width positions of the image tokens in the rotary embedding.</summary>
        public const float ImageRopeScale = 0.5f;

        public new PreTrainedTokenizerBase Tokenizer { get; }
        public Flux3Transformer Transformer { get; }

        private FlowMatchEulerDiscreteScheduler FlowMatchScheduler => (FlowMatchEulerDiscreteScheduler)Scheduler;

        /// <summary>
        /// A pipeline of the given parts, which it disposes. The tokenizer is the one of the text encoder, for example
        /// from <see cref="GgufTokenizer.Load"/>. <paramref name="textEncoderOutLayers"/> overrides
        /// <see cref="TextEncoderOutLayers"/>, for text encoders with fewer layers.
        /// </summary>
        public Flux3KleinPipeline(Flux3Transformer transformer, TextEncoder textEncoder, VaeDecoder vaeDecoder,
            PreTrainedTokenizerBase tokenizer, BackendType backend = BackendType.GPUCompute, int[] textEncoderOutLayers = null)
            : base(vaeDecoder, textEncoder, null, new FlowMatchEulerDiscreteScheduler(new SchedulerConfig { Shift = Shift }, backend), null, backend) {
            if (!transformer.Config.FlowMap) {
                throw new NotSupportedException($"{nameof(Flux3KleinPipeline)} runs the step-distilled FLUX.3 models, whose transformer is a flow map.");
            }
            Transformer = transformer;
            Tokenizer = tokenizer;
            Config = new PipelineConfig { ClassName = nameof(Flux3KleinPipeline) };
            textEncoder.SetOutLayers(textEncoderOutLayers ?? TextEncoderOutLayers);
        }

        /// <summary>
        /// The image size is a multiple of this: the VAE downsamples by <see cref="DiffusionPipeline.VaeScaleFactor"/>,
        /// and the latents are patchified by 2.
        /// </summary>
        private int SizeMultiple => VaeScaleFactor * 2;

        public override Text2ImageParameters GetDefaultParameters() {
            return new Text2ImageParameters() {
                Height = 1024,
                Width = 1024,
                NumInferenceSteps = 16,
                GuidanceScale = 1f,
                NumImagesPerPrompt = 1,
            };
        }

        protected override void CheckInputs() {
            base.CheckInputs();
            if (negativePrompt != null) {
                throw new ArgumentException($"{GetType().Name} does not support a negative prompt yet.");
            }
            if (guidanceRescale > 0f) {
                throw new ArgumentException($"{GetType().Name} does not support `GuidanceRescale`.");
            }
            if (height % SizeMultiple != 0 || width % SizeMultiple != 0) {
                throw new ArgumentException($"`height` and `width` have to be divisible by {SizeMultiple} but are {height} and {width}.");
            }
        }

        protected override async Task<ImagePipelineOutput> RunAsync(bool sync) {
            int channels = Transformer.Config.InChannels;
            int latentHeight = height / SizeMultiple;
            int latentWidth = width / SizeMultiple;
            int numImages = batchSize * numImagesPerPrompt;
            var shape = new TensorShape(numImages, channels, latentHeight, latentWidth);
            if (latents == null) {
                latents = _ops.RandomNormal(shape, 0, 1, seed.Value);
            } else if (latents.shape != shape) {
                throw new ArgumentException($"Unexpected latents shape, got {latents.shape}, expected {shape}");
            }
            Tensor<float> imgIds = ImageIds(latentHeight, latentWidth);
            float[] sigmas = ArrayUtils.Linspace(1.0f, 1.0f / numInferenceSteps, numInferenceSteps);

            // One image at a time, so a batch needs no more GPU memory than one image.
            var images = new List<Tensor<float>>(numImages);
            Tensor<float> promptEmbeds = null;
            Tensor<float> txtIds = null;
            for (int n = 0; n < numImages; n++) {
                if (n % numImagesPerPrompt == 0) {
                    promptEmbeds = await EncodePromptAsync(TextParameters.Prompt[n / numImagesPerPrompt], sync);
                    txtIds = TextIds(promptEmbeds.shape[1]);
                }
                // To tokens: (1, h * w, channels).
                Tensor<float> image1 = _ops.Split(latents, axis: 0, n, n + 1);
                Tensor<float> packed = _ops.Transpose(_ops.Reshape(image1, new TensorShape(1, channels, latentHeight * latentWidth)), new[] { 0, 2, 1 });
                FlowMatchScheduler.SetTimesteps(sigmas, null);
                float[] timesteps = Scheduler.Timesteps;
                for (int i = 0; i < timesteps.Length; i++) {
                    float t = timesteps[i];
                    // A flow map takes the timestep that the step jumps to: the next one, 0 after the last.
                    float next = i + 1 < timesteps.Length ? timesteps[i + 1] : 0f;
                    Tensor<float> timestep = _ops.NewTensor(new TensorShape(1), new[] { t / 1000f });
                    Tensor<float> target = _ops.NewTensor(new TensorShape(1), new[] { next / 1000f });

                    _ops.ExecuteCommandBufferAndClear();
                    Tensor<float> noisePred = await Transformer.ExecuteAsync(packed, promptEmbeds, timestep, target, imgIds, txtIds, sync);
                    packed = Scheduler.Step(new Scheduler.StepArgs(noisePred, t, packed)).PrevSample;

                    if (callback != null) {
                        _ops.ExecuteCommandBufferAndClear();
                        callback.Invoke(i, t, packed);
                    }
                }

                Tensor<float> unpacked = _ops.Reshape(_ops.Transpose(packed, new[] { 0, 2, 1 }), image1.shape);
                _ops.ExecuteCommandBufferAndClear();
                Tensor<float> image = await VaeDecoder.ExecuteAsync(unpacked, sync);
                images.Add(_ops.Clip(ImageProcessor.PostProcess(image), 0f, 1f));
            }
            Tensor<float> output = images.Count == 1 ? images[0] : _ops.Concatenate(images, axis: 0);
            return new ImagePipelineOutput(OwnedCopy(output), CreateMetadata());
        }
        /// <summary>
        /// The token ids, attention mask and positions of a prompt, as diffusers'
        /// <c>Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds</c> makes them: the prompt in Qwen3-VL's chat template,
        /// right-padded to a multiple of <see cref="PadMultiple"/> tokens. The positions are 0, 1, 2, ..., and 1 for
        /// the padding, as the transformers version that FLUX.3 was trained with gives them.
        /// </summary>
        internal (int[] ids, int[] mask, int[] positions) Tokenize(string text) {
            string chat = $"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n";
            int length = Tokenizer.Encode(chat, truncation: Truncation.LongestFirst, maxLength: MaxSequenceLength).InputIds.Count();
            if (Tokenizer.Encode(chat).InputIds.Count() > MaxSequenceLength) {
                UnityEngine.Debug.LogWarning($"A part of your input was truncated because the text encoder can only handle {MaxSequenceLength} tokens.");
            }
            int padded = Math.Min((length + PadMultiple - 1) / PadMultiple * PadMultiple, MaxSequenceLength);
            var encoding = Tokenizer.Encode(chat, padding: Padding.MaxLength, truncation: Truncation.LongestFirst,
                maxLength: padded, returnAttentionMask: true);
            int[] ids = encoding.InputIds.ToArray();
            int[] mask = encoding.AttentionMask.ToArray();
            int[] positions = Enumerable.Range(0, ids.Length).Select(i => mask[i] == 0 ? 1 : i).ToArray();
            return (ids, mask, positions);
        }

        private async Task<Tensor<float>> EncodePromptAsync(string text, bool sync) {
            var (ids, mask, positions) = Tokenize(text);
            var shape = new TensorShape(1, ids.Length);
            await TextEncoder.ExecuteAsync(_ops.NewTensor(shape, ids), _ops.NewTensor(shape, mask), _ops.NewTensor(shape, positions), sync);
            return CopyOwnedOutput(TextEncoder, 0);
        }

        /// <summary>
        /// The (t, h, w, l) position of each image token: (0, y / 2, x / 2, 0), row by row. diffusers' <c>_prepare_image_ids</c>.
        /// </summary>
        private Tensor<float> ImageIds(int latentHeight, int latentWidth) {
            float[] ids = new float[latentHeight * latentWidth * 4];
            for (int y = 0; y < latentHeight; y++) {
                for (int x = 0; x < latentWidth; x++) {
                    int i = (y * latentWidth + x) * 4;
                    ids[i + 1] = y * ImageRopeScale;
                    ids[i + 2] = x * ImageRopeScale;
                }
            }
            return _ops.NewTensor(new TensorShape(1, latentHeight * latentWidth, 4), ids);
        }

        /// <summary>
        /// The (t, h, w, l) position of each text token: (0, 0, 0, l). diffusers' <c>_prepare_text_ids</c>.
        /// </summary>
        private Tensor<float> TextIds(int length) {
            float[] ids = new float[length * 4];
            for (int l = 0; l < length; l++) {
                ids[l * 4 + 3] = l;
            }
            return _ops.NewTensor(new TensorShape(1, length, 4), ids);
        }

        protected override IEnumerable<ModelRunner> Models => base.Models.Append(Transformer);

        public override void Dispose() {
            base.Dispose();
            Transformer?.Dispose();
        }

        /// <summary>
        /// Loads the pipeline from single files of one repository through AI Model Hub, for example
        /// <c>AtomicChat/FLUX-3-Image-Klein-GGUF</c>: the transformer and the text encoder from GGUF files, the VAE
        /// from a <c>.safetensors</c> file. The tokenizer comes from the GGUF file of the text encoder. Without waiting:
        /// works in the Editor and for bundled or already downloaded models on Windows, macOS, Linux, and iOS.
        /// </summary>
        /// <param name="modelId">The repository of the files, declared in a model-hub-manifest.json.</param>
        /// <param name="transformer">The GGUF file of the transformer, for example <c>FLUX-3-Image-Klein-Q8_0.gguf</c>.</param>
        /// <param name="textEncoder">The GGUF file of the Qwen3-VL text encoder, for example
        /// <c>text_encoders/Qwen3-VL-4B-Instruct-Q8_0.gguf</c>.</param>
        /// <param name="vae">The <c>.safetensors</c> file of the VAE, for example <c>vae/ae.safetensors</c>.</param>
        public static Flux3KleinPipeline FromSingleFile(string modelId, string transformer, string textEncoder, string vae,
            BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadSingleFileAsync(modelId, transformer, textEncoder, vae, true, backend, null, default));
        }

        /// <inheritdoc cref="FromSingleFile"/>
        /// <remarks>Works on every platform except the Web.</remarks>
        public static Task<Flux3KleinPipeline> FromSingleFileAsync(string modelId, string transformer, string textEncoder, string vae,
            BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadSingleFileAsync(modelId, transformer, textEncoder, vae, false, backend, progress, cancellationToken);
        }

        private static async Task<Flux3KleinPipeline> LoadSingleFileAsync(string modelId, string transformer, string textEncoder, string vae,
            bool sync, BackendType backend, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            var files = await OpenAsync(modelId, HubRequest.Files(modelId, transformer, textEncoder, vae), sync, progress, cancellationToken);
            string textEncoderPath = await files.GetFilePathAsync(textEncoder);
            var tokenizer = GgufTokenizer.Load(GgufFile.Open(textEncoderPath));
            string transformerPath = await files.GetFilePathAsync(transformer);
            string vaePath = await files.GetFilePathAsync(vae);
            return await DisposeOnFailure(track => {
                var t = Flux3Transformer.FromGguf(transformerPath, backend); track(t);
                var e = TextEncoder.FromGguf(textEncoderPath, backend); track(e);
                var v = VaeDecoder.FromSafetensors(vaePath, backend); track(v);
                return Task.FromResult(new Flux3KleinPipeline(t, e, v, tokenizer, backend) { ModelId = modelId });
            });
        }
    }
}
