using Doji.AI.Transformers;
using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Pipeline for text-to-image generation using Stable Diffusion XL with ControlNet guidance.
    /// </summary>
    /// <remarks>
    /// StableDiffusionXLControlNetPipeline of diffusers (pipeline_controlnet_sd_xl.py).
    /// Not implemented yet: <see cref="ControlNetModel"/> cannot run a model.
    /// </remarks>
    public partial class StableDiffusionXLControlNetPipeline : StableDiffusionXLPipelineBase, IControlnetPipeline {

        public ControlNetModel Controlnet { get; }

        public VaeImageProcessor ControlImageProcessor { get; }

        public StableDiffusionXLControlNetPipeline(
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            ClipTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            TextEncoder textEncoder2,
            ClipTokenizer tokenizer2,
            ControlNetModel controlnet,
            BackendType backend) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend)
        {
            Controlnet = controlnet;
            ControlImageProcessor = new VaeImageProcessor(vaeScaleFactor: VaeScaleFactor, doNormalize: false, backend: backend);
        }

        public override Parameters GetDefaultParameters() {
            return new Parameters() {
                NumInferenceSteps = 50,
                GuidanceScale = 5.0f,
                NumImagesPerPrompt = 1,
                Eta = 0.0f,
                ControlnetConditioningScale = 1.0f,
                GuessMode = false,
                ControlGuidanceStart = 0.0f,
                ControlGuidanceEnd = 1.0f,
                CropsCoordsTopLeft = (0, 0),
            };
        }

        protected override Task<Tensor<float>> GenerateAsync(Parameters parameters, bool sync) {
            throw new NotImplementedException($"{nameof(StableDiffusionXLControlNetPipeline)} does not run the ControlNet yet.");
        }

        public override void Dispose() {
            base.Dispose();
            ControlImageProcessor?.Dispose();
        }
    }
}
