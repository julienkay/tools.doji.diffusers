using Doji.AI.Transformers;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Stable Diffusion XL image-to-image pipeline.
    /// </summary>
    /// <remarks>
    /// StableDiffusionXLImg2ImgPipeline of diffusers (pipeline_stable_diffusion_xl_img2img.py).
    /// </remarks>
    public partial class StableDiffusionXLImg2ImgPipeline : StableDiffusionXLPipelineBase, IImg2ImgPipeline {

        public StableDiffusionXLImg2ImgPipeline(
            VaeEncoder vaeEncoder,
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            ClipTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            TextEncoder textEncoder2,
            ClipTokenizer tokenizer2,
            BackendType backend) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend, vaeEncoder) { }

        public override Parameters GetDefaultParameters() {
            return new Parameters() {
                Strength = 0.3f,
                NumInferenceSteps = 50,
                GuidanceScale = 5.0f,
                NumImagesPerPrompt = 1,
                Eta = 0.0f,
                GuidanceRescale = 0.0f,
                CropsCoordsTopLeft = (0, 0),
                AestheticScore = 6.0f,
                NegativeAestheticScore = 2.5f,
            };
        }

        protected override async Task<Tensor<float>> GenerateAsync(Parameters parameters, bool sync) {
            InitGenerate(parameters);

            var embeddings = await EncodePromptAsync(prompt, numImagesPerPrompt, doClassifierFreeGuidance, negativePrompt, sync: sync);

            image = ImageProcessor.PreProcess(image);

            Scheduler.SetTimesteps(numInferenceSteps);
            (float[] timesteps, _) = GetImg2ImgTimesteps(numInferenceSteps, strength);
            latents = await PrepareImg2ImgLatentsAsync(timesteps[0], sync);

            height = latents.shape[2] * VaeScaleFactor;
            width = latents.shape[3] * VaeScaleFactor;
            originalSize ??= (height, width);
            targetSize ??= (height, width);

            (Tensor<float> addTimeIds, Tensor<float> addNegTimeIds) = GetImg2ImgAddTimeIds();

            latents = await DenoiseAsync(timesteps, embeddings, sync, addTimeIds, addNegTimeIds);
            return await DecodeAsync(latents, sync);
        }

        /// <summary>
        /// <c>StableDiffusionXLImg2ImgPipeline._get_add_time_ids</c> of diffusers: a refiner conditions on the aesthetic score.
        /// </summary>
        private (Tensor<float>, Tensor<float>) GetImg2ImgAddTimeIds() {
            var config = (StableDiffusionXLPipelineConfig)Config;
            if (config.RequiresAestheticsScore) {
                return (GetAddTimeIds(originalSize.Value, cropsCoordsTopLeft.Value, aestheticScore),
                        GetAddTimeIds(originalSize.Value, cropsCoordsTopLeft.Value, negativeAestheticScore));
            }
            Tensor<float> addTimeIds = GetAddTimeIds(originalSize.Value, cropsCoordsTopLeft.Value, targetSize.Value.width, targetSize.Value.height);
            return (addTimeIds, addTimeIds);
        }
    }
}
