using Doji.AI.Transformers;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Stable Diffusion image-to-image pipeline.
    /// </summary>
    /// <remarks>
    /// StableDiffusionImg2ImgPipeline of diffusers (pipeline_stable_diffusion_img2img.py).
    /// </remarks>
    public partial class StableDiffusionImg2ImgPipeline : DiffusionPipeline, IImg2ImgPipeline {

        public StableDiffusionImg2ImgPipeline(
            VaeEncoder vaeEncoder,
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            ClipTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            BackendType backend) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend, vaeEncoder) { }

        public override Parameters GetDefaultParameters() {
            return new Parameters() {
                Strength = 0.8f,
                NumInferenceSteps = 50,
                GuidanceScale = 7.5f,
                NumImagesPerPrompt = 1,
                Eta = 0.0f,
                GuidanceRescale = 0.0f,
            };
        }

        protected override async Task<Tensor<float>> GenerateAsync(Parameters parameters, bool sync) {
            InitGenerate(parameters);

            var embeddings = await EncodePromptAsync(prompt, numImagesPerPrompt, doClassifierFreeGuidance, negativePrompt, sync: sync);

            image = ImageProcessor.PreProcess(image);

            Scheduler.SetTimesteps(numInferenceSteps);
            (float[] timesteps, _) = GetImg2ImgTimesteps(numInferenceSteps, strength);
            latents = await PrepareImg2ImgLatentsAsync(timesteps[0], sync);

            latents = await DenoiseAsync(timesteps, embeddings, sync);
            return await DecodeAsync(latents, sync);
        }
    }
}
