using Newtonsoft.Json;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The config of diffusers' <c>ControlNetModel</c>: the config of the UNet it copies, and its conditioning.
    /// </summary>
    public class ControlNetConfig : UnetConfig {

        [JsonProperty("conditioning_channels")]
        public int? ConditioningChannels { get; set; }

        [JsonProperty("conditioning_embedding_out_channels")]
        public int[] ConditioningEmbeddingOutChannels { get; set; }

        /// <summary><c>rgb</c> or <c>bgr</c>: the channel order of the conditioning image the ControlNet was trained on.</summary>
        [JsonProperty("controlnet_conditioning_channel_order")]
        public string ControlnetConditioningChannelOrder { get; set; }

        [JsonProperty("global_pool_conditions")]
        public bool GlobalPoolConditions { get; set; }
    }
}
