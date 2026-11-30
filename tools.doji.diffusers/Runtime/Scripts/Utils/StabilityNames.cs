using System.Collections.Generic;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The tensor names of the original Stability AI checkpoints (the layout of the <c>ldm</c> and <c>sgm</c> code), for
    /// the diffusers names that the model builders ask for. The inverse of the conversion functions of diffusers'
    /// <c>loaders/single_file_utils.py</c>: <c>convert_ldm_unet_checkpoint</c>, <c>convert_ldm_vae_checkpoint</c>,
    /// <c>convert_ldm_clip_checkpoint</c> and <c>convert_open_clip_checkpoint</c>.
    /// </summary>
    internal static class StabilityNames {

        public const string UnetPrefix = "model.diffusion_model.";
        public const string VaePrefix = "first_stage_model.";
        public const string ClipPrefix = "conditioner.embedders.0.transformer.";
        public const string OpenClipPrefix = "conditioner.embedders.1.model.";

        private static readonly (string Diffusers, string Stability)[] Resnet = {
            ("norm1", "in_layers.0"), ("conv1", "in_layers.2"), ("norm2", "out_layers.0"), ("conv2", "out_layers.3"),
            ("time_emb_proj", "emb_layers.1"), ("conv_shortcut", "skip_connection"),
        };

        private static readonly Dictionary<string, string> UnetFixed = new() {
            ["time_embedding.linear_1"] = "time_embed.0", ["time_embedding.linear_2"] = "time_embed.2",
            ["add_embedding.linear_1"] = "label_emb.0.0", ["add_embedding.linear_2"] = "label_emb.0.2",
            ["conv_in"] = "input_blocks.0.0", ["conv_norm_out"] = "out.0", ["conv_out"] = "out.2",
        };

        /// <summary>
        /// The name of a UNet tensor. The input blocks are numbered over all down blocks: each down block has
        /// <paramref name="layersPerBlock"/> layers and a downsampler; each up block has one layer more.
        /// </summary>
        /// <param name="upBlockHasAttention">Whether an up block has attentions, which put its upsampler at index 2 of
        /// its last layer instead of 1.</param>
        public static string Unet(string name, int layersPerBlock, System.Func<int, bool> upBlockHasAttention) {
            string[] p = name.Split('.');
            int last = name.LastIndexOf('.');
            if (UnetFixed.TryGetValue(name.Substring(0, last), out var fixedName)) {
                return UnetPrefix + fixedName + name.Substring(last);
            }
            int n = layersPerBlock + 1;
            if (p[0] == "down_blocks" || p[0] == "up_blocks") {
                int b = int.Parse(p[1]);
                bool down = p[0] == "down_blocks";
                switch (p[2]) {
                    case "downsamplers":
                        return $"{UnetPrefix}input_blocks.{(b + 1) * n}.0.op.{Join(p, 5)}";
                    case "upsamplers":
                        return $"{UnetPrefix}output_blocks.{b * n + layersPerBlock}.{(upBlockHasAttention(b) ? 2 : 1)}.conv.{Join(p, 5)}";
                    default:
                        int l = int.Parse(p[3]);
                        int index = down ? 1 + b * n + l : b * n + l;
                        string blocks = down ? "input_blocks" : "output_blocks";
                        return p[2] == "resnets"
                            ? $"{UnetPrefix}{blocks}.{index}.0.{ResnetName(Join(p, 4))}"
                            : $"{UnetPrefix}{blocks}.{index}.1.{Join(p, 4)}";
                }
            }
            if (p[0] == "mid_block") {
                return p[1] == "resnets"
                    ? $"{UnetPrefix}middle_block.{(p[2] == "0" ? 0 : 2)}.{ResnetName(Join(p, 3))}"
                    : $"{UnetPrefix}middle_block.1.{Join(p, 3)}";
            }
            return UnetPrefix + name;
        }

        /// <summary>
        /// The name of a VAE tensor without the prefix of the checkpoint, as Black Forest Labs' <c>ae.safetensors</c>
        /// has it too. The up blocks count from the last.
        /// </summary>
        public static string Vae(string name, int upBlocks) {
            name = name.Replace(".conv_norm_out.", ".norm_out.").Replace(".conv_shortcut.", ".nin_shortcut.")
                .Replace(".mid_block.resnets.0.", ".mid.block_1.").Replace(".mid_block.resnets.1.", ".mid.block_2.")
                .Replace(".mid_block.attentions.0.group_norm.", ".mid.attn_1.norm.")
                .Replace(".mid_block.attentions.0.to_q.", ".mid.attn_1.q.")
                .Replace(".mid_block.attentions.0.to_k.", ".mid.attn_1.k.")
                .Replace(".mid_block.attentions.0.to_v.", ".mid.attn_1.v.")
                .Replace(".mid_block.attentions.0.to_out.0.", ".mid.attn_1.proj_out.");
            string[] p = name.Split('.');
            if (p.Length > 3 && (p[1] == "up_blocks" || p[1] == "down_blocks")) {
                bool up = p[1] == "up_blocks";
                int i = int.Parse(p[2]);
                string block = up ? $"up.{upBlocks - 1 - i}" : $"down.{i}";
                string rest = Join(p, 3).Replace("resnets.", "block.").Replace("upsamplers.0.", "upsample.").Replace("downsamplers.0.", "downsample.");
                return $"{p[0]}.{block}.{rest}";
            }
            return name;
        }

        /// <summary>The name of a tensor of the CLIP-L text encoder (<c>CLIPTextModel</c>).</summary>
        public static string Clip(string name) => ClipPrefix + name;

        /// <summary>
        /// The name of a tensor of the OpenCLIP text encoder (<c>CLIPTextModelWithProjection</c>). The checkpoint holds
        /// q, k and v of each layer in one <c>in_proj</c> tensor: the builder asks for <c>self_attn.in_proj</c>.
        /// </summary>
        public static string OpenClip(string name) {
            switch (name) {
                case "text_model.embeddings.position_embedding.weight": return OpenClipPrefix + "positional_embedding";
                case "text_model.embeddings.token_embedding.weight": return OpenClipPrefix + "token_embedding.weight";
                case "text_projection.weight": return OpenClipPrefix + "text_projection";
            }
            name = name.Replace("text_model.final_layer_norm.", "ln_final.")
                .Replace("text_model.encoder.layers.", "transformer.resblocks.")
                .Replace("layer_norm1", "ln_1").Replace("layer_norm2", "ln_2")
                .Replace(".mlp.fc1.", ".mlp.c_fc.").Replace(".mlp.fc2.", ".mlp.c_proj.")
                .Replace(".self_attn.in_proj.weight", ".attn.in_proj_weight").Replace(".self_attn.in_proj.bias", ".attn.in_proj_bias")
                .Replace(".self_attn.", ".attn.");
            return OpenClipPrefix + name;
        }

        /// <summary>The OpenCLIP tensors that hold [in, out]: the text projection multiplies as <c>x @ P</c>.</summary>
        public static readonly ISet<string> OpenClipTransposed = new HashSet<string> { "text_projection.weight" };

        private static string ResnetName(string name) {
            foreach (var (diffusers, stability) in Resnet) {
                name = name.Replace(diffusers, stability);
            }
            return name;
        }

        private static string Join(string[] parts, int start) => string.Join(".", parts, start, parts.Length - start);
    }
}
