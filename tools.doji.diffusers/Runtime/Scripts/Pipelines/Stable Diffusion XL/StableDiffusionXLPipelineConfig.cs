using Newtonsoft.Json;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The <c>model_index.json</c> of an SDXL pipeline.
    /// </summary>
    public partial class StableDiffusionXLPipelineConfig : PipelineConfig {
        [JsonProperty("force_zeros_for_empty_prompt")]
        public bool ForceZerosForEmptyPrompt { get; set; }

        [JsonProperty("add_watermarker")]
        public object AddWatermarker { get; set; }

        [JsonProperty("requires_aesthetics_score")]
        public virtual bool RequiresAestheticsScore { get; set; }
    }
}
