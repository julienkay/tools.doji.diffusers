using Doji.AI.Transformers;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Stable Diffusion XL text-to-image pipeline.
    /// </summary>
    /// <remarks>
    /// StableDiffusionXLPipeline of diffusers (pipeline_stable_diffusion_xl.py).
    /// </remarks>
    public partial class StableDiffusionXLPipeline : StableDiffusionXLPipelineBase, ITxt2ImgPipeline {

        public StableDiffusionXLPipeline(
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            ClipTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            TextEncoder textEncoder2,
            ClipTokenizer tokenizer2,
            BackendType backend) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend) { }

        public override Parameters GetDefaultParameters() {
            return new Parameters() {
                Height = Unet.Config.SampleSize * VaeScaleFactor,
                Width = Unet.Config.SampleSize * VaeScaleFactor,
                NumInferenceSteps = 50,
                GuidanceScale = 5.0f,
                NumImagesPerPrompt = 1,
                Eta = 0.0f,
                GuidanceRescale = 0.0f,
                CropsCoordsTopLeft = (0, 0),
            };
        }

        protected override async Task<Tensor<float>> GenerateAsync(Parameters parameters, bool sync) {
            InitGenerate(parameters);
            originalSize ??= (height, width);
            targetSize ??= (height, width);

            var embeddings = await EncodePromptAsync(prompt, numImagesPerPrompt, doClassifierFreeGuidance, negativePrompt, sync: sync);

            Scheduler.SetTimesteps(numInferenceSteps);
            PrepareLatents();

            Tensor<float> addTimeIds = GetAddTimeIds(originalSize.Value, cropsCoordsTopLeft.Value, targetSize.Value.width, targetSize.Value.height);

            latents = await DenoiseAsync(Scheduler.Timesteps, embeddings, sync, addTimeIds, addTimeIds);
            return await DecodeAsync(latents, sync);
        }
    }
}
