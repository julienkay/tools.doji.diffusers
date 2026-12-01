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
    public partial class StableDiffusionPipeline : DiffusionPipeline<Text2ImageParameters, ImagePipelineOutput>, IText2ImagePipeline {

        public StableDiffusionPipeline(
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            CLIPTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            BackendType backend) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend) { }

        public override Text2ImageParameters GetDefaultParameters() {
            return new Text2ImageParameters() {
                Height = Unet.Config.SampleSize * VaeScaleFactor,
                Width = Unet.Config.SampleSize * VaeScaleFactor,
                NumInferenceSteps = 50,
                GuidanceScale = 7.5f,
                NumImagesPerPrompt = 1,
                Eta = 0.0f,
                GuidanceRescale = 0.0f,
            };
        }

        protected override async Task<ImagePipelineOutput> RunAsync(bool sync) {
            var embeddings = await EncodePromptAsync(prompt, numImagesPerPrompt, doClassifierFreeGuidance, negativePrompt, sync: sync);

            Scheduler.SetTimesteps(numInferenceSteps);
            PrepareLatents();

            latents = await DenoiseAsync(Scheduler.Timesteps, embeddings, sync);
            return new ImagePipelineOutput(OwnedCopy(await DecodeAsync(latents, sync)), CreateMetadata());
        }
    }
}
