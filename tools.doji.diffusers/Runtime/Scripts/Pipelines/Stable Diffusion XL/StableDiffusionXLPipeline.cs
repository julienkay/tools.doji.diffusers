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
    public partial class StableDiffusionXLPipeline : StableDiffusionXLPipelineBase<StableDiffusionXLParameters>, IText2ImagePipeline {

        public StableDiffusionXLPipeline(
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            CLIPTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            TextEncoder textEncoder2,
            CLIPTokenizer tokenizer2,
            BackendType backend) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend) { }

        // diffusers: default_sample_size is 128 when the UNet config has no sample_size.
        private int DefaultSampleSize => Unet.Config.SampleSize > 0 ? Unet.Config.SampleSize : 128;

        public override StableDiffusionXLParameters GetDefaultParameters() {
            return new StableDiffusionXLParameters() {
                Height = DefaultSampleSize * VaeScaleFactor,
                Width = DefaultSampleSize * VaeScaleFactor,
                NumInferenceSteps = 50,
                GuidanceScale = 5.0f,
                NumImagesPerPrompt = 1,
                Eta = 0.0f,
                GuidanceRescale = 0.0f,
                CropsCoordsTopLeft = (0, 0),
            };
        }

        protected override async Task<ImagePipelineOutput> RunAsync(bool sync) {
            Parameters.OriginalSize ??= (height, width);
            Parameters.TargetSize ??= (height, width);

            var embeddings = await EncodePromptAsync(prompt, numImagesPerPrompt, doClassifierFreeGuidance, negativePrompt, sync: sync);

            Scheduler.SetTimesteps(numInferenceSteps);
            PrepareLatents();

            var target = Parameters.TargetSize.Value;
            Tensor<float> addTimeIds = GetAddTimeIds(Parameters.OriginalSize.Value, Parameters.CropsCoordsTopLeft.Value, target.height, target.width);

            latents = await DenoiseAsync(Scheduler.Timesteps, embeddings, sync, addTimeIds, addTimeIds);
            return new ImagePipelineOutput(OwnedCopy(await DecodeAsync(latents, sync)), CreateMetadata());
        }

        ImagePipelineOutput IText2ImagePipeline.Generate(Text2ImageParameters parameters) => SyncTask.Run(GenerateAsync(parameters, sync: true));

        Task<ImagePipelineOutput> IText2ImagePipeline.GenerateAsync(Text2ImageParameters parameters) => GenerateAsync(parameters, sync: false);
    }
}
