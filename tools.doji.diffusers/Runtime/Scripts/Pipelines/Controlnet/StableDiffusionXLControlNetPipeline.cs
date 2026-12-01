using Doji.AI.Transformers;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Pipeline for text-to-image generation using Stable Diffusion XL with ControlNet guidance.
    /// </summary>
    /// <remarks>
    /// StableDiffusionXLControlNetPipeline of diffusers (pipeline_controlnet_sd_xl.py), with one ControlNet.
    /// The UNet takes the residuals of the ControlNet, so it loads from weights in diffusers' own format or from a
    /// single Stability AI checkpoint, not from an ONNX or <c>.sentis</c> model.
    /// </remarks>
    public partial class StableDiffusionXLControlNetPipeline : StableDiffusionXLPipelineBase<StableDiffusionXLControlNetParameters> {

        public ControlNetModel Controlnet { get; }

        public VaeImageProcessor ControlImageProcessor { get; }

        /// <summary>The conditioning image of the current generation, prepared for the ControlNet.</summary>
        private Tensor<float> _controlImage;

        /// <summary>Whether the current generation runs in guess mode, as diffusers decides it.</summary>
        private bool _guessMode;

        /// <param name="unet">A UNet that takes the residuals of the ControlNet.</param>
        public StableDiffusionXLControlNetPipeline(
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            CLIPTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            TextEncoder textEncoder2,
            CLIPTokenizer tokenizer2,
            ControlNetModel controlnet,
            BackendType backend) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend)
        {
            Controlnet = controlnet ?? throw new ArgumentNullException(nameof(controlnet));
            ControlImageProcessor = new VaeImageProcessor(vaeScaleFactor: VaeScaleFactor, doNormalize: false, backend: backend);
            _residualOps = new Ops(backend);
        }

        public override StableDiffusionXLControlNetParameters GetDefaultParameters() {
            return new StableDiffusionXLControlNetParameters() {
                NumInferenceSteps = 50,
                GuidanceScale = 5.0f,
                NumImagesPerPrompt = 1,
                Eta = 0.0f,
                GuidanceRescale = 0.0f,
                ControlnetConditioningScale = 1.0f,
                GuessMode = false,
                ControlGuidanceStart = 0.0f,
                ControlGuidanceEnd = 1.0f,
                CropsCoordsTopLeft = (0, 0),
            };
        }

        private float controlGuidanceStart => Parameters.ControlGuidanceStart.Value;
        private float controlGuidanceEnd => Parameters.ControlGuidanceEnd.Value;

        protected override void CheckInputs() {
            base.CheckInputs();
            if (Parameters.Image == null) {
                throw new ArgumentException($"Please provide an 'Image' to generate images with a {GetType().Name}.");
            }
            if (controlGuidanceStart >= controlGuidanceEnd) {
                throw new ArgumentException($"control guidance start: {controlGuidanceStart} cannot be larger or equal to control guidance end: {controlGuidanceEnd}.");
            }
            if (controlGuidanceStart < 0.0f) {
                throw new ArgumentException($"control guidance start: {controlGuidanceStart} can't be smaller than 0.");
            }
            if (controlGuidanceEnd > 1.0f) {
                throw new ArgumentException($"control guidance end: {controlGuidanceEnd} can't be larger than 1.0.");
            }
        }

        protected override async Task<ImagePipelineOutput> RunAsync(bool sync) {
            ControlImageProcessor._ops.FlushTensors();
            _guessMode = Parameters.GuessMode.Value || Controlnet.Config.GlobalPoolConditions;

            var embeddings = await EncodePromptAsync(prompt, numImagesPerPrompt, doClassifierFreeGuidance, negativePrompt, sync: sync);

            _controlImage = PrepareImage(Parameters.Height ?? -1, Parameters.Width ?? -1);
            height = _controlImage.shape[2];
            width = _controlImage.shape[3];

            Scheduler.SetTimesteps(numInferenceSteps);
            PrepareLatents();

            Parameters.OriginalSize ??= (height, width);
            Parameters.TargetSize ??= (height, width);
            var target = Parameters.TargetSize.Value;
            Tensor<float> addTimeIds = GetAddTimeIds(Parameters.OriginalSize.Value, Parameters.CropsCoordsTopLeft.Value, target.height, target.width);

            latents = await DenoiseAsync(Scheduler.Timesteps, embeddings, sync, addTimeIds, addTimeIds);
            return new ImagePipelineOutput(OwnedCopy(await DecodeAsync(latents, sync)), CreateMetadata());
        }

        /// <summary>
        /// <c>prepare_image</c> of diffusers: the conditioning image resized to a multiple of the VAE scale factor,
        /// repeated for each image to generate, and twice for classifier-free guidance outside guess mode.
        /// </summary>
        private Tensor<float> PrepareImage(int height, int width) {
            Tensor<float> controlImage = ControlImageProcessor.PreProcess(image, height, width);
            int repeatBy = controlImage.shape[0] == 1 ? batchSize * numImagesPerPrompt : numImagesPerPrompt;
            if (repeatBy > 1) {
                controlImage = RepeatPerPrompt(controlImage, repeatBy);
            }
            if (doClassifierFreeGuidance && !_guessMode) {
                controlImage = _ops.Concatenate(controlImage, controlImage, axis: 0);
            }
            return controlImage;
        }

        private protected override async Task<(IReadOnlyList<Tensor<float>> Down, Tensor<float> Mid)> ControlNetResidualsAsync(
            int step, int steps, float t, Tensor<float> latentModelInput, Tensor<float> promptEmbeds, Tensor<float> addTextEmbeds,
            Tensor<float> addTimeIds, bool sync)
        {
            // In guess mode with guidance, the ControlNet sees only the conditional batch.
            Tensor<float> controlInput = latentModelInput, controlEmbeds = promptEmbeds, controlTextEmbeds = addTextEmbeds, controlTimeIds = addTimeIds;
            bool conditionalOnly = _guessMode && doClassifierFreeGuidance;
            if (conditionalOnly) {
                controlInput = Scheduler.ScaleModelInput(latents, t);
                controlEmbeds = _ops.SplitHalf(promptEmbeds, axis: 0).b;
                controlTextEmbeds = _ops.SplitHalf(addTextEmbeds, axis: 0).b;
                controlTimeIds = _ops.SplitHalf(addTimeIds, axis: 0).b;
            }

            // controlnet_keep: whether this step lies between control_guidance_start and control_guidance_end.
            bool keep = !((float)step / steps < controlGuidanceStart || (float)(step + 1) / steps > controlGuidanceEnd);
            float condScale = Parameters.ControlnetConditioningScale.Value * (keep ? 1f : 0f);

            using var timestep = new Tensor<float>(new TensorShape(1), new[] { t });
            _ops.ExecuteCommandBufferAndClear();
            var (down, mid) = await Controlnet.ExecuteAsync(controlInput, timestep, controlEmbeds, _controlImage, controlTextEmbeds, controlTimeIds, sync);

            // conditioning_scale, in guess mode from 0.1 for the first residual to 1 for the mid block.
            float[] scales = ResidualScales(down.Length, condScale, _guessMode && !Controlnet.Config.GlobalPoolConditions);
            var scaled = new Tensor<float>[down.Length];
            for (int i = 0; i < down.Length; i++) {
                scaled[i] = Unconditional(_residualOps.Mul(down[i], scales[i]), conditionalOnly);
            }
            Tensor<float> scaledMid = Unconditional(_residualOps.Mul(mid, scales[down.Length]), conditionalOnly);
            _residualOps.ExecuteCommandBufferAndClear();
            return (scaled, scaledMid);
        }

        /// <summary>
        /// The residuals of one step, flushed after its UNet ran. The pipeline's own <c>_ops</c> would keep the
        /// residuals of all steps until the end of the run.
        /// </summary>
        private readonly Ops _residualOps;

        private protected override void FreeControlNetResiduals() {
            _residualOps.FlushTensors();
        }

        /// <summary>
        /// The scales of the residuals: <paramref name="condScale"/>, or in guess mode
        /// <c>torch.logspace(-1, 0, count + 1) * condScale</c>, the last one for the mid block.
        /// </summary>
        internal static float[] ResidualScales(int count, float condScale, bool guess) {
            return Enumerable.Range(0, count + 1)
                .Select(i => guess ? (float)Math.Pow(10.0, -1.0 + (double)i / count) * condScale : condScale)
                .ToArray();
        }

        /// <summary>A residual of the conditional batch with zeros for the unconditional batch before it.</summary>
        private Tensor<float> Unconditional(Tensor<float> residual, bool conditionalOnly) {
            return conditionalOnly ? _residualOps.Concatenate(_residualOps.Zeros<float>(residual.shape), residual, axis: 0) : residual;
        }

        protected override IEnumerable<ModelRunner> Models => base.Models.Append(Controlnet);

        private protected override void ConfigureOffload(ModelOffload offload) {
            offload.KeepTogether(Unet, Controlnet);
        }

        public override void Dispose() {
            base.Dispose();
            Controlnet?.Dispose();
            ControlImageProcessor?.Dispose();
            _residualOps?.Dispose();
        }
    }
}
