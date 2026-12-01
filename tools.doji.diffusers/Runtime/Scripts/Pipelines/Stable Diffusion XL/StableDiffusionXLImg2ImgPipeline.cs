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
    public partial class StableDiffusionXLImg2ImgPipeline : StableDiffusionXLPipelineBase<StableDiffusionXLImg2ImgParameters>, IImage2ImagePipeline {

        public StableDiffusionXLImg2ImgPipeline(
            VaeEncoder vaeEncoder,
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            CLIPTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            TextEncoder textEncoder2,
            CLIPTokenizer tokenizer2,
            BackendType backend) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend, vaeEncoder) { }

        public override StableDiffusionXLImg2ImgParameters GetDefaultParameters() {
            return new StableDiffusionXLImg2ImgParameters() {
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

        protected override async Task<ImagePipelineOutput> RunAsync(bool sync) {
            var embeddings = await EncodePromptAsync(prompt, numImagesPerPrompt, doClassifierFreeGuidance, negativePrompt, sync: sync);

            image = ImageProcessor.PreProcess(image);

            Scheduler.SetTimesteps(numInferenceSteps);
            (float[] timesteps, _) = GetImg2ImgTimesteps(numInferenceSteps, Parameters.Strength.Value);
            latents = await PrepareImg2ImgLatentsAsync(timesteps[0], sync);

            height = latents.shape[2] * VaeScaleFactor;
            width = latents.shape[3] * VaeScaleFactor;
            Parameters.OriginalSize ??= (height, width);
            Parameters.TargetSize ??= (height, width);

            (Tensor<float> addTimeIds, Tensor<float> addNegTimeIds) = GetImg2ImgAddTimeIds();

            latents = await DenoiseAsync(timesteps, embeddings, sync, addTimeIds, addNegTimeIds);
            return new ImagePipelineOutput(OwnedCopy(await DecodeAsync(latents, sync)), CreateMetadata());
        }

        /// <summary>
        /// <c>StableDiffusionXLImg2ImgPipeline._get_add_time_ids</c> of diffusers: a refiner conditions on the aesthetic score.
        /// </summary>
        private (Tensor<float>, Tensor<float>) GetImg2ImgAddTimeIds() {
            var config = (StableDiffusionXLPipelineConfig)Config;
            var originalSize = Parameters.OriginalSize.Value;
            var crops = Parameters.CropsCoordsTopLeft.Value;
            if (config.RequiresAestheticsScore) {
                return (GetAddTimeIds(originalSize, crops, Parameters.AestheticScore.Value),
                        GetAddTimeIds(originalSize, crops, Parameters.NegativeAestheticScore.Value));
            }
            var target = Parameters.TargetSize.Value;
            Tensor<float> addTimeIds = GetAddTimeIds(originalSize, crops, target.height, target.width);
            return (addTimeIds, addTimeIds);
        }

        ImagePipelineOutput IImage2ImagePipeline.Generate(Image2ImageParameters parameters) => SyncTask.Run(GenerateAsync(parameters, sync: true));

        Task<ImagePipelineOutput> IImage2ImagePipeline.GenerateAsync(Image2ImageParameters parameters) => GenerateAsync(parameters, sync: false);
    }
}
