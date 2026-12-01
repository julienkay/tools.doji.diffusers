using Doji.AI.ModelHub;
using Doji.AI.Transformers;
using Doji.Downloads;
using Newtonsoft.Json;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// FLUX.2 [klein] text-to-image pipeline.
    /// </summary>
    /// <remarks>
    /// Flux2KleinPipeline of diffusers (pipeline_flux2_klein.py), for the ONNX layout that
    /// <c>tools/flux2/flux2_onnx.py</c> exports. Image conditioning is not supported yet.
    /// </remarks>
    public partial class Flux2KleinPipeline : DiffusionPipeline<Text2ImageParameters, ImagePipelineOutput>, IText2ImagePipeline {

        /// <summary>
        /// The prompt length of the text encoder, diffusers' <c>max_sequence_length</c>.
        /// </summary>
        public const int MaxSequenceLength = 512;

        private Flux2KleinPipelineConfig _config;
        public override PipelineConfig Config {
            get { return _config; }
            protected set { _config = value as Flux2KleinPipelineConfig; }
        }

        public new Qwen2Tokenizer Tokenizer { get; }
        public Flux2Transformer Transformer { get; }

        /// <summary>
        /// A step-distilled model runs without classifier-free guidance.
        /// </summary>
        private bool IsDistilled => _config?.IsDistilled ?? false;

        private FlowMatchEulerDiscreteScheduler FlowMatchScheduler => Scheduler as FlowMatchEulerDiscreteScheduler
            ?? throw new InvalidOperationException($"{nameof(Flux2KleinPipeline)} needs a {nameof(FlowMatchEulerDiscreteScheduler)}, not a {Scheduler.GetType().Name}.");

        public Flux2KleinPipeline(
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            Qwen2Tokenizer tokenizer,
            Scheduler scheduler,
            Flux2Transformer transformer,
            BackendType backend) : base(vaeDecoder, textEncoder, null, scheduler, null, backend)
        {
            Tokenizer = tokenizer;
            Transformer = transformer;
        }

        /// <summary>
        /// The image size is a multiple of this: the VAE downsamples by <see cref="DiffusionPipeline.VaeScaleFactor"/>,
        /// and the latents are patchified by 2.
        /// </summary>
        private int SizeMultiple => VaeScaleFactor * 2;

        public override Text2ImageParameters GetDefaultParameters() {
            return new Text2ImageParameters() {
                Height = 128 * VaeScaleFactor,
                Width = 128 * VaeScaleFactor,
                // diffusers defaults to 50 steps; a distilled model is made for 4.
                NumInferenceSteps = IsDistilled ? 4 : 50,
                GuidanceScale = 4.0f,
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
            bool guidance = guidanceScale > 1.0f && !IsDistilled;
            Tensor<float> negativePromptEmbeds = guidance ? await EncodePromptAsync("", sync) : null;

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
            Tensor<int> imgIds = LatentIds(latentHeight, latentWidth);
            int numTokens = latentHeight * latentWidth;
            float[] sigmas = ArrayUtils.Linspace(1.0f, 1.0f / numInferenceSteps, numInferenceSteps);

            // One image at a time, so a batch needs no more GPU memory than one image.
            var images = new List<Tensor<float>>(numImages);
            Tensor<float> promptEmbeds = null;
            Tensor<int> txtIds = null;
            for (int n = 0; n < numImages; n++) {
                if (n % numImagesPerPrompt == 0) {
                    promptEmbeds = await EncodePromptAsync(TextParameters.Prompt[n / numImagesPerPrompt], sync);
                    txtIds = TextIds(promptEmbeds.shape[1]);
                }
                Tensor<float> packed = Pack(_ops.Split(latents, axis: 0, n, n + 1));
                FlowMatchScheduler.SetTimesteps(sigmas, ComputeEmpiricalMu(numTokens, numInferenceSteps));
                float[] timesteps = Scheduler.Timesteps;

                for (int i = 0; i < timesteps.Length; i++) {
                    float t = timesteps[i];
                    Tensor<float> timestep = _ops.NewTensor(new TensorShape(1), new[] { t / 1000f });

                    _ops.ExecuteCommandBufferAndClear();
                    Tensor<float> noisePred = await Transformer.ExecuteAsync(packed, promptEmbeds, timestep, imgIds, txtIds, sync);
                    if (guidance) {
                        noisePred = _ops.Copy(noisePred);
                        _ops.ExecuteCommandBufferAndClear();
                        Tensor<float> negativeNoisePred = await Transformer.ExecuteAsync(packed, negativePromptEmbeds, timestep, imgIds, txtIds, sync);
                        noisePred = _ops.Add(negativeNoisePred, _ops.Mul(guidanceScale, _ops.Sub(noisePred, negativeNoisePred)));
                    }

                    packed = Scheduler.Step(new Scheduler.StepArgs(noisePred, t, packed)).PrevSample;

                    if (callback != null) {
                        _ops.ExecuteCommandBufferAndClear();
                        callback.Invoke(i, t, packed);
                    }
                }

                Tensor<float> unpacked = _ops.Reshape(_ops.Transpose(packed, new[] { 0, 2, 1 }), new TensorShape(1, channels, latentHeight, latentWidth));
                _ops.ExecuteCommandBufferAndClear();
                Tensor<float> image = await VaeDecoder.ExecuteAsync(unpacked, sync);
                images.Add(_ops.Clip(ImageProcessor.PostProcess(image), 0f, 1f));
            }
            Tensor<float> output = images.Count == 1 ? images[0] : _ops.Concatenate(images, axis: 0);
            return new ImagePipelineOutput(OwnedCopy(output), CreateMetadata());
        }
        /// <summary>
        /// The prompt embeddings, as diffusers' <c>_get_qwen3_prompt_embeds</c> computes them: the prompt in
        /// Qwen3's chat template without thinking, padded to <see cref="MaxSequenceLength"/>. The text encoder
        /// stacks the hidden states of the pipeline's <c>text_encoder_out_layers</c>.
        /// </summary>
        private async Task<Tensor<float>> EncodePromptAsync(string text, bool sync) {
            string chat = $"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            var encoding = Tokenizer.Encode(chat, padding: Padding.MaxLength, truncation: Truncation.LongestFirst,
                maxLength: MaxSequenceLength, returnAttentionMask: true);
            int[] ids = encoding.InputIds.ToArray();
            int[] mask = encoding.AttentionMask.ToArray();
            if (Tokenizer.Encode(chat).InputIds.Count() > MaxSequenceLength) {
                UnityEngine.Debug.LogWarning($"A part of your input was truncated because the text encoder can only handle {MaxSequenceLength} tokens.");
            }
            var shape = new TensorShape(1, MaxSequenceLength);
            await TextEncoder.ExecuteAsync(_ops.NewTensor(shape, ids), _ops.NewTensor(shape, mask), sync);
            return CopyOwnedOutput(TextEncoder, 0);
        }

        /// <summary>
        /// (batch, channels, h, w) to (batch, h * w, channels), diffusers' <c>_pack_latents</c>.
        /// </summary>
        private Tensor<float> Pack(Tensor<float> latents) {
            TensorShape s = latents.shape;
            return _ops.Transpose(_ops.Reshape(latents, new TensorShape(s[0], s[1], s[2] * s[3])), new[] { 0, 2, 1 });
        }

        /// <summary>
        /// The (t, h, w, l) position of each image token: (0, y, x, 0), row by row. diffusers' <c>_prepare_latent_ids</c>.
        /// </summary>
        private Tensor<int> LatentIds(int latentHeight, int latentWidth) {
            int[] ids = new int[latentHeight * latentWidth * 4];
            for (int y = 0; y < latentHeight; y++) {
                for (int x = 0; x < latentWidth; x++) {
                    int i = (y * latentWidth + x) * 4;
                    ids[i + 1] = y;
                    ids[i + 2] = x;
                }
            }
            return _ops.NewTensor(new TensorShape(1, latentHeight * latentWidth, 4), ids);
        }

        /// <summary>
        /// The (t, h, w, l) position of each text token: (0, 0, 0, l). diffusers' <c>_prepare_text_ids</c>.
        /// </summary>
        private Tensor<int> TextIds(int length) {
            int[] ids = new int[length * 4];
            for (int l = 0; l < length; l++) {
                ids[l * 4 + 3] = l;
            }
            return _ops.NewTensor(new TensorShape(1, length, 4), ids);
        }

        /// <summary>
        /// The shift of the schedule for an image of <paramref name="imageSeqLen"/> tokens and
        /// <paramref name="numSteps"/> steps, diffusers' <c>compute_empirical_mu</c>.
        /// </summary>
        public static float ComputeEmpiricalMu(int imageSeqLen, int numSteps) {
            const double a1 = 8.73809524e-05, b1 = 1.89833333;
            const double a2 = 0.00016927, b2 = 0.45666666;
            if (imageSeqLen > 4300) {
                return (float)(a2 * imageSeqLen + b2);
            }
            double m200 = a2 * imageSeqLen + b2;
            double m10 = a1 * imageSeqLen + b1;
            double a = (m200 - m10) / 190.0;
            double b = m200 - 200.0 * a;
            return (float)(a * numSteps + b);
        }

        protected override IEnumerable<ModelRunner> Models => base.Models.Append(Transformer);

        public override void Dispose() {
            base.Dispose();
            Transformer?.Dispose();
        }

        /// <inheritdoc cref="FromPretrained"/>
        public static Task<Flux2KleinPipeline> FromPretrainedAsync(string model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null,
            CancellationToken cancellationToken = default, Flux2Transformer transformer = null, TextEncoder textEncoder = null) {
            return LoadAsAsync(Request(model, transformer, textEncoder), false, backend, progress, cancellationToken, (files, config, b) => LoadAsync(files, config, b, transformer, textEncoder));
        }

        /// <summary>
        /// Loads the pipeline through AI Model Hub, as diffusers' <c>from_pretrained</c>.
        /// </summary>
        /// <param name="model">The repository of the pipeline, for example <c>julienkay/FLUX.2-klein-4B-sentis-uint8</c>.</param>
        /// <param name="transformer">A transformer to use instead of the one of <paramref name="model"/>, for example
        /// from <see cref="Flux2Transformer.FromSingleFile"/>. The repository then needs no <c>transformer</c> files.
        /// The pipeline disposes it.</param>
        /// <param name="textEncoder">A text encoder to use instead of the one of <paramref name="model"/>, for example
        /// from <see cref="TextEncoder.FromSingleFile"/>. The repository then needs no <c>text_encoder</c> files.
        /// The pipeline disposes it.</param>
        public static Flux2KleinPipeline FromPretrained(string model, BackendType backend = BackendType.GPUCompute,
            Flux2Transformer transformer = null, TextEncoder textEncoder = null) {
            return SyncTask.Run(LoadAsAsync(Request(model, transformer, textEncoder), true, backend, null, default, (files, config, b) => LoadAsync(files, config, b, transformer, textEncoder)));
        }

        private static HubRequest Request(string model, Flux2Transformer transformer, TextEncoder textEncoder) {
            var passed = new System.Collections.Generic.List<string>();
            if (transformer != null) passed.Add("transformer");
            if (textEncoder != null) passed.Add("text_encoder");
            return PipelineFiles.Request(model, false, passed.ToArray());
        }

        internal static Task<Flux2KleinPipeline> LoadAsync(ModelRepository files, PipelineConfig config, BackendType backend) {
            return LoadAsync(files, config, backend, null, null);
        }

        private static Task<Flux2KleinPipeline> LoadAsync(ModelRepository files, PipelineConfig config, BackendType backend,
            Flux2Transformer transformer, TextEncoder textEncoder) {
            return DisposeOnFailure(async track => {
                var tokenizer = Qwen2Tokenizer.FromTokenizerJson(await files.ReadTextAsync("tokenizer/tokenizer.json"),
                    TokenizerConfig.Deserialize(await files.ReadTextAsync("tokenizer/tokenizer_config.json")));
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                if (textEncoder == null) {
                    textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                }
                // A text encoder from a GGUF file is built for the layers of this pipeline.
                textEncoder.SetOutLayers((config as Flux2KleinPipelineConfig)?.TextEncoderOutLayers);
                if (transformer == null) {
                    transformer = await Flux2Transformer.FromPretrainedAsync(files, backend); track(transformer);
                }
                return new Flux2KleinPipeline(vaeDecoder, textEncoder, tokenizer, scheduler, transformer, backend) {
                    ModelId = files.ModelId,
                    Config = config,
                };
            });
        }
    }

    /// <summary>
    /// The <c>model_index.json</c> of a FLUX.2 [klein] pipeline.
    /// </summary>
    public class Flux2KleinPipelineConfig : PipelineConfig {

        [JsonProperty("is_distilled")]
        public bool IsDistilled { get; set; }

        /// <summary>
        /// The text encoder layers whose hidden states make the prompt embeddings. The export bakes them into the text encoder.
        /// </summary>
        [JsonProperty("text_encoder_out_layers")]
        public int[] TextEncoderOutLayers { get; set; }
    }
}
