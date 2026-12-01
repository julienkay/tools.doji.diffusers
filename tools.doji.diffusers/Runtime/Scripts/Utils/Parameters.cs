using Doji.AI.Transformers;
using Newtonsoft.Json;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// A function that a pipeline calls after each denoising step. <paramref name="latents"/> belongs to the
    /// pipeline and is valid only during the call.
    /// </summary>
    public delegate void PipelineCallback(int step, float timestep, Tensor<float> latents);

    /// <summary>
    /// The arguments of a pipeline run that all pipelines have. Null means the default of the pipeline, which
    /// <see cref="DiffusionPipeline{TParameters, TOutput}.GetDefaultParameters"/> shows.
    /// </summary>
    /// <remarks>
    /// A pipeline takes its own parameters class or a base class of it. It works on a copy, so the same object can
    /// run many times. The JSON names are the argument names of diffusers.
    /// </remarks>
    [JsonObject(ItemNullValueHandling = NullValueHandling.Ignore)]
    public abstract class PipelineParameters {

        /// <summary>
        /// The number of denoising steps. More steps usually give a better image and take longer.
        /// </summary>
        [JsonProperty("num_inference_steps")]
        public int? NumInferenceSteps { get; set; }

        /// <summary>
        /// The seed of the random noise. Set it to make a run deterministic. Without it, the pipeline picks a seed,
        /// which the metadata of the output holds.
        /// </summary>
        [JsonProperty("seed")]
        public int? Seed { get; set; }

        /// <summary>
        /// Noise to start from, sampled from a Gaussian distribution, instead of noise from <see cref="Seed"/>.
        /// </summary>
        [JsonIgnore]
        public Tensor<float> Latents { get; set; }

        /// <summary>
        /// A function that the pipeline calls after each denoising step.
        /// </summary>
        [JsonIgnore]
        public PipelineCallback Callback { get; set; }

        /// <summary>
        /// Sets each option that is null here to its value in <paramref name="source"/>, for the options that both
        /// classes have.
        /// </summary>
        internal virtual void FillFrom(PipelineParameters source) {
            NumInferenceSteps ??= source.NumInferenceSteps;
            Seed ??= source.Seed;
            Latents ??= source.Latents;
            Callback ??= source.Callback;
        }
    }

    /// <summary>
    /// The arguments of a text-to-image pipeline, for example <see cref="StableDiffusionPipeline"/>.
    /// </summary>
    public class Text2ImageParameters : PipelineParameters {

        /// <summary>
        /// The prompt or prompts that guide the image generation. A <c>string</c> converts to it.
        /// </summary>
        [JsonProperty("prompt"), JsonConverter(typeof(PromptConverter))]
        public Input Prompt { get; set; }

        /// <summary>
        /// The prompt or prompts that guide what not to include in the image. Ignored without guidance
        /// (<see cref="GuidanceScale"/> 1 or less).
        /// </summary>
        [JsonProperty("negative_prompt"), JsonConverter(typeof(PromptConverter))]
        public Input NegativePrompt { get; set; }

        /// <summary>
        /// The height in pixels of the image.
        /// </summary>
        [JsonProperty("height")]
        public int? Height { get; set; }

        /// <summary>
        /// The width in pixels of the image.
        /// </summary>
        [JsonProperty("width")]
        public int? Width { get; set; }

        /// <summary>
        /// The guidance scale of <see href="https://arxiv.org/abs/2207.12598">Classifier-Free Diffusion Guidance</see>,
        /// <c>w</c> of equation 2 of the <see href="https://arxiv.org/pdf/2205.11487.pdf">Imagen paper</see>. Guidance
        /// runs when the scale is greater than 1. A higher scale follows the prompt more closely, usually at the cost
        /// of image quality.
        /// </summary>
        [JsonProperty("guidance_scale")]
        public float? GuidanceScale { get; set; }

        /// <summary>
        /// The number of images per prompt. Only 1 is supported.
        /// </summary>
        [JsonProperty("num_images_per_prompt")]
        public int? NumImagesPerPrompt { get; set; }

        /// <summary>
        /// The parameter eta of the <see href="https://arxiv.org/abs/2010.02502">DDIM paper</see>. Only
        /// <see cref="DDIMScheduler"/> uses it.
        /// </summary>
        [JsonProperty("eta")]
        public float? Eta { get; set; }

        /// <summary>
        /// The guidance rescale factor of <see href="https://arxiv.org/pdf/2305.08891.pdf">Common Diffusion Noise
        /// Schedules and Sample Steps are Flawed</see>, <c>phi</c> in equation 16. It fixes overexposure with zero
        /// terminal SNR.
        /// </summary>
        [JsonProperty("guidance_rescale")]
        public float? GuidanceRescale { get; set; }

        internal override void FillFrom(PipelineParameters source) {
            base.FillFrom(source);
            if (source is Text2ImageParameters s) {
                Prompt ??= s.Prompt;
                NegativePrompt ??= s.NegativePrompt;
                Height ??= s.Height;
                Width ??= s.Width;
                GuidanceScale ??= s.GuidanceScale;
                NumImagesPerPrompt ??= s.NumImagesPerPrompt;
                Eta ??= s.Eta;
                GuidanceRescale ??= s.GuidanceRescale;
            }
        }
    }

    /// <summary>
    /// A prompt in JSON as diffusers has it: a string, or an array of strings for a batch. Also reads the
    /// <c>{"Type", "Value"}</c> objects of <see cref="InputConverter"/>.
    /// </summary>
    internal sealed class PromptConverter : JsonConverter<Input> {

        public override void WriteJson(JsonWriter writer, Input value, JsonSerializer serializer) {
            switch (value) {
                case SingleInput single:
                    writer.WriteValue(single.Text);
                    break;
                case BatchInput batch:
                    serializer.Serialize(writer, batch.Sequence);
                    break;
                default:
                    new InputConverter().WriteJson(writer, value, serializer);
                    break;
            }
        }

        public override Input ReadJson(JsonReader reader, System.Type objectType, Input existingValue, bool hasExistingValue, JsonSerializer serializer) {
            switch (reader.TokenType) {
                case JsonToken.Null:
                    return null;
                case JsonToken.String:
                    return new SingleInput((string)reader.Value);
                case JsonToken.StartArray:
                    return new BatchInput(serializer.Deserialize<System.Collections.Generic.List<string>>(reader));
                default:
                    return (Input)new InputConverter().ReadJson(reader, objectType, existingValue, serializer);
            }
        }
    }

    /// <summary>
    /// The arguments of an image-to-image pipeline, for example <see cref="StableDiffusionImg2ImgPipeline"/>.
    /// The image sets the size: <see cref="Text2ImageParameters.Width"/> and <see cref="Text2ImageParameters.Height"/>
    /// must be null.
    /// </summary>
    public class Image2ImageParameters : Text2ImageParameters, IImageParameters {

        /// <summary>
        /// The image to start from, in [0, 1]. A <c>Texture</c> or a <c>Tensor&lt;float&gt;</c> converts to it.
        /// </summary>
        [JsonIgnore]
        public PipelineImageInput Image { get; set; }

        /// <summary>
        /// How much to change <see cref="Image"/>, from 0 to 1. The pipeline adds more noise to the image the larger
        /// the strength, and runs <c>NumInferenceSteps * Strength</c> steps. At 1 the image is noise.
        /// </summary>
        [JsonProperty("strength")]
        public float? Strength { get; set; }

        internal override void FillFrom(PipelineParameters source) {
            base.FillFrom(source);
            if (source is Image2ImageParameters s) {
                Image ??= s.Image;
                Strength ??= s.Strength;
            }
        }
    }

    /// <summary>
    /// The arguments of <see cref="StableDiffusionXLPipeline"/>: the micro-conditioning of SDXL, section 2.2 of
    /// <see href="https://huggingface.co/papers/2307.01952">SDXL: Improving Latent Diffusion Models for
    /// High-Resolution Image Synthesis</see>.
    /// </summary>
    public class StableDiffusionXLParameters : Text2ImageParameters {

        /// <summary>
        /// The size the image appears to be resampled from, (height, width). Null for the size of the image.
        /// </summary>
        [JsonProperty("original_size")]
        public (int height, int width)? OriginalSize { get; set; }

        /// <summary>
        /// The position the image appears to be cropped at. (0, 0) gives well-centered images.
        /// </summary>
        [JsonProperty("crops_coords_top_left")]
        public (int top, int left)? CropsCoordsTopLeft { get; set; }

        /// <summary>
        /// The size the image is meant to have, (height, width). Null for the size of the image.
        /// </summary>
        [JsonProperty("target_size")]
        public (int height, int width)? TargetSize { get; set; }

        internal override void FillFrom(PipelineParameters source) {
            base.FillFrom(source);
            if (source is StableDiffusionXLParameters s) {
                OriginalSize ??= s.OriginalSize;
                CropsCoordsTopLeft ??= s.CropsCoordsTopLeft;
                TargetSize ??= s.TargetSize;
            }
        }
    }

    /// <summary>
    /// The arguments of <see cref="StableDiffusionXLImg2ImgPipeline"/>.
    /// </summary>
    public class StableDiffusionXLImg2ImgParameters : Image2ImageParameters {

        /// <inheritdoc cref="StableDiffusionXLParameters.OriginalSize"/>
        [JsonProperty("original_size")]
        public (int height, int width)? OriginalSize { get; set; }

        /// <inheritdoc cref="StableDiffusionXLParameters.CropsCoordsTopLeft"/>
        [JsonProperty("crops_coords_top_left")]
        public (int top, int left)? CropsCoordsTopLeft { get; set; }

        /// <inheritdoc cref="StableDiffusionXLParameters.TargetSize"/>
        [JsonProperty("target_size")]
        public (int height, int width)? TargetSize { get; set; }

        /// <summary>
        /// The aesthetic score that the positive condition simulates. Only a refiner uses it
        /// (<c>requires_aesthetics_score</c>).
        /// </summary>
        [JsonProperty("aesthetic_score")]
        public float? AestheticScore { get; set; }

        /// <summary>
        /// The aesthetic score that the negative condition simulates. Only a refiner uses it.
        /// </summary>
        [JsonProperty("negative_aesthetic_score")]
        public float? NegativeAestheticScore { get; set; }

        internal override void FillFrom(PipelineParameters source) {
            base.FillFrom(source);
            if (source is StableDiffusionXLImg2ImgParameters s) {
                OriginalSize ??= s.OriginalSize;
                CropsCoordsTopLeft ??= s.CropsCoordsTopLeft;
                TargetSize ??= s.TargetSize;
                AestheticScore ??= s.AestheticScore;
                NegativeAestheticScore ??= s.NegativeAestheticScore;
            }
        }
    }

    /// <summary>
    /// The arguments of <see cref="StableDiffusionXLControlNetPipeline"/>.
    /// </summary>
    public class StableDiffusionXLControlNetParameters : StableDiffusionXLParameters, IImageParameters {

        /// <summary>
        /// The conditioning image of the ControlNet, in [0, 1], for example a map of edges. It sets the size of the
        /// image when <see cref="Text2ImageParameters.Width"/> and <see cref="Text2ImageParameters.Height"/> are null.
        /// </summary>
        [JsonIgnore]
        public PipelineImageInput Image { get; set; }

        /// <summary>
        /// The factor of the outputs of the ControlNet before the UNet adds them.
        /// </summary>
        [JsonProperty("controlnet_conditioning_scale")]
        public float? ControlnetConditioningScale { get; set; }

        /// <summary>
        /// Whether the ControlNet tries to recognize the content of the image without the prompt. A
        /// <see cref="Text2ImageParameters.GuidanceScale"/> between 3 and 5 is recommended.
        /// </summary>
        [JsonProperty("guess_mode")]
        public bool? GuessMode { get; set; }

        /// <summary>
        /// The fraction of the steps after which the ControlNet starts.
        /// </summary>
        [JsonProperty("control_guidance_start")]
        public float? ControlGuidanceStart { get; set; }

        /// <summary>
        /// The fraction of the steps after which the ControlNet stops.
        /// </summary>
        [JsonProperty("control_guidance_end")]
        public float? ControlGuidanceEnd { get; set; }

        internal override void FillFrom(PipelineParameters source) {
            base.FillFrom(source);
            if (source is StableDiffusionXLControlNetParameters s) {
                Image ??= s.Image;
                ControlnetConditioningScale ??= s.ControlnetConditioningScale;
                GuessMode ??= s.GuessMode;
                ControlGuidanceStart ??= s.ControlGuidanceStart;
                ControlGuidanceEnd ??= s.ControlGuidanceEnd;
            }
        }
    }
}
