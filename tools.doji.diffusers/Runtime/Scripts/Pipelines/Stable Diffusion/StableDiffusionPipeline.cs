using Doji.AI.Transformers;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Stable Diffusion text-to-image pipeline.
    /// </summary>
    /// <remarks>
    /// StableDiffusionPipeline of diffusers (pipeline_stable_diffusion.py).
    /// </remarks>
    public partial class StableDiffusionPipeline : DiffusionPipeline, ITxt2ImgPipeline {

        public StableDiffusionPipeline(
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            CLIPTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            BackendType backend) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend) { }

        public override Parameters GetDefaultParameters() {
            return new Parameters() {
                Height = Unet.Config.SampleSize * VaeScaleFactor,
                Width = Unet.Config.SampleSize * VaeScaleFactor,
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

            Scheduler.SetTimesteps(numInferenceSteps);
            PrepareLatents();

            latents = await DenoiseAsync(Scheduler.Timesteps, embeddings, sync);
            return await DecodeAsync(latents, sync);
        }
    }
}
