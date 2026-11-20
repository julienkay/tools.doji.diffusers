using System;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// A diffusion model hosted on Hugging Face, and the repository paths of its pipeline components.
    /// The files are delivered by AI Model Hub (<c>tools.doji.model-hub</c>): list the model in a
    /// <c>model-hub-manifest.json</c> and download it in <c>Window &gt; AI Model Hub</c>.
    /// </summary>
    public class DiffusionModel : IEquatable<DiffusionModel> {

        /// <summary>
        /// The package id that owns the default model manifest.
        /// </summary>
        public const string PackageId = "tools.doji.diffusers";

        /// <summary>
        /// The string identifying the diffusion model. (e.g. "stabilityai/sdxl-turbo")
        /// </summary>
        public string ModelId { get; }

        /// <summary>
        /// The owner of the repository. (e.g. "stabilityai")
        /// </summary>
        public string Owner { get; }

        /// <summary>
        /// The name of the model. (e.g. "sdxl-turbo")
        /// </summary>
        public string ModelName { get; }

        public DiffusionModel(string modelId) {
            string[] parts = modelId?.Split('/');
            if (parts == null || parts.Length != 2 || string.IsNullOrWhiteSpace(parts[0]) || string.IsNullOrWhiteSpace(parts[1])) {
                throw new ArgumentException($"ModelId '{modelId}' has invalid format. Use 'owner/name'.", nameof(modelId));
            }
            ModelId = modelId;
            Owner = parts[0];
            ModelName = parts[1];
        }

        public static implicit operator DiffusionModel(string modelId) => new DiffusionModel(modelId);

        public bool Equals(DiffusionModel other) => other is not null && string.Equals(ModelId, other.ModelId, StringComparison.OrdinalIgnoreCase);

        public override bool Equals(object obj) => Equals(obj as DiffusionModel);

        public override int GetHashCode() => StringComparer.OrdinalIgnoreCase.GetHashCode(ModelId);

        public override string ToString() => ModelId;

        /// <summary>
        /// The model's page on Hugging Face. Review its license there.
        /// </summary>
        public string Url => $"https://huggingface.co/{ModelId}";

        /* Repository paths of the pipeline components (diffusers ONNX layout). */

        public const string ModelIndex          = "model_index.json";
        public const string SchedulerConfig     = "scheduler/scheduler_config.json";
        public const string TextEncoder         = "text_encoder/model.onnx";
        public const string TextEncoderConfig   = "text_encoder/config.json";
        public const string Merges              = "tokenizer/merges.txt";
        public const string SpecialTokensMap    = "tokenizer/special_tokens_map.json";
        public const string TokenizerConfig     = "tokenizer/tokenizer_config.json";
        public const string Vocab               = "tokenizer/vocab.json";
        public const string Unet                = "unet/model.onnx";
        public const string UnetConfig          = "unet/config.json";
        public const string VaeDecoder          = "vae_decoder/model.onnx";
        public const string VaeDecoderConfig    = "vae_decoder/config.json";
        public const string VaeEncoder          = "vae_encoder/model.onnx";
        public const string VaeEncoderConfig    = "vae_encoder/config.json";

        /* SDXL */
        public const string TextEncoder2        = "text_encoder_2/model.onnx";
        public const string TextEncoderConfig2  = "text_encoder_2/config.json";
        public const string Merges2             = "tokenizer_2/merges.txt";
        public const string SpecialTokensMap2   = "tokenizer_2/special_tokens_map.json";
        public const string TokenizerConfig2    = "tokenizer_2/tokenizer_config.json";
        public const string Vocab2              = "tokenizer_2/vocab.json";

        /* FLUX.2 */
        public const string TokenizerJson       = "tokenizer/tokenizer.json";
        public const string Transformer         = "transformer/model.onnx";
        public const string TransformerConfig   = "transformer/config.json";

        public static readonly DiffusionModel SD_1_5 = new DiffusionModel("julienkay/stable-diffusion-v1-5");
        public static readonly DiffusionModel SD_2_1 = new DiffusionModel("julienkay/stable-diffusion-2-1");
        public static readonly DiffusionModel SD_XL_BASE = new DiffusionModel("stabilityai/stable-diffusion-xl-base-1.0");
        public static readonly DiffusionModel SD_TURBO = new DiffusionModel("julienkay/sd-turbo");
        public static readonly DiffusionModel SD_XL_TURBO = new DiffusionModel("stabilityai/sdxl-turbo");

        /// <summary>
        /// The model <see cref="StableDiffusion"/> loads when none is given.
        /// </summary>
        public static readonly DiffusionModel Default = SD_TURBO;

        /* all the validated models */
        public static readonly DiffusionModel[] ValidatedModels = new DiffusionModel[] {
            SD_1_5,
            SD_2_1,
            SD_XL_BASE,
            SD_TURBO,
            SD_XL_TURBO,
        };
    }
}
