using System;
using Unity.InferenceEngine;
using static Doji.AI.Diffusers.GraphLayers;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The decoder of diffusers' <c>AutoencoderKL</c> and <c>AutoencoderKLFlux2</c>, from weights with the tensor names
    /// of diffusers: <c>post_quant_conv</c>, then <c>decoder</c>. The encoder is never read.
    /// </summary>
    internal static class VaeDecoderGraph {

        // The eps of the GroupNorm layers of diffusers' Decoder.
        private const float Eps = 1e-6f;

        /// <summary>The image (batch, out_channels, 8 h, 8 w) of the latents (batch, latent_channels, h, w).</summary>
        public static FunctionalTensor Decode(IWeights w, FunctionalTensor latents, int groups) {
            FunctionalTensor Resnet(FunctionalTensor x, string name) {
                var h = Conv(w, Silu(GroupNorm(w, x, name + ".norm1", groups, Eps)), name + ".conv1");
                h = Conv(w, Silu(GroupNorm(w, h, name + ".norm2", groups, Eps)), name + ".conv2");
                var shortcut = w.Has(name + ".conv_shortcut.weight") ? Conv(w, x, name + ".conv_shortcut") : x;
                return shortcut + h;
            }
            // The attention of the mid block: one head over all positions, with a residual connection.
            FunctionalTensor MidAttention(FunctionalTensor x, string name) {
                var tokens = GroupNorm(w, x, name + ".group_norm", groups, Eps).Reshape(new[] { 0, 0, -1 }).Transpose(1, 2);
                return x + Attention(w, tokens, tokens, name, 1).Transpose(1, 2).ReshapeLike(x);
            }

            int upBlocks = Count(w, "decoder.up_blocks.{0}.resnets.0.conv1.weight");
            int layers = Count(w, "decoder.up_blocks.0.resnets.{0}.conv1.weight");
            var x = w.Has("post_quant_conv.weight") ? Conv(w, latents, "post_quant_conv") : latents;
            x = Conv(w, x, "decoder.conv_in");
            x = Resnet(x, "decoder.mid_block.resnets.0");
            x = MidAttention(x, "decoder.mid_block.attentions.0");
            x = Resnet(x, "decoder.mid_block.resnets.1");
            for (int i = 0; i < upBlocks; i++) {
                for (int j = 0; j < layers; j++) {
                    x = Resnet(x, $"decoder.up_blocks.{i}.resnets.{j}");
                }
                if (i < upBlocks - 1) {
                    x = Conv(w, Functional.Interpolate(x, scaleFactor: new[] { 2f, 2f }), $"decoder.up_blocks.{i}.upsamplers.0.conv");
                }
            }
            return Conv(w, Silu(GroupNorm(w, x, "decoder.conv_norm_out", groups, Eps)), "decoder.conv_out");
        }

        /// <summary>The number of tensors <c>format</c> with <c>{0}</c> = 0, 1, ... that the weights have.</summary>
        public static int Count(IWeights w, string format) {
            int count = 0;
            while (w.Has(string.Format(format, count))) {
                count++;
            }
            return count;
        }
    }
}
