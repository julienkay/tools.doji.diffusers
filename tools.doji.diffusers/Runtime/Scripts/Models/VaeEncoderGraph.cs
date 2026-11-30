using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;
using static Doji.AI.Diffusers.GraphLayers;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The encoder of diffusers' <c>AutoencoderKL</c>, from weights with the tensor names of diffusers: <c>encoder</c>,
    /// then <c>quant_conv</c>. The output is the mean of the latent distribution, as diffusers'
    /// <c>latent_dist.mode()</c> gives it. The decoder is never read.
    /// </summary>
    internal static class VaeEncoderGraph {

        // The eps of the GroupNorm layers of diffusers' Encoder.
        private const float Eps = 1e-6f;

        /// <summary>The latent mean (batch, latent_channels, h / 8, w / 8) of the image (batch, in_channels, h, w).</summary>
        public static FunctionalTensor Encode(IWeights w, FunctionalTensor image, int groups, int latentChannels) {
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

            int downBlocks = VaeDecoderGraph.Count(w, "encoder.down_blocks.{0}.resnets.0.conv1.weight");
            int layers = VaeDecoderGraph.Count(w, "encoder.down_blocks.0.resnets.{0}.conv1.weight");
            var x = Conv(w, image, "encoder.conv_in");
            for (int i = 0; i < downBlocks; i++) {
                for (int j = 0; j < layers; j++) {
                    x = Resnet(x, $"encoder.down_blocks.{i}.resnets.{j}");
                }
                if (i < downBlocks - 1) {
                    // diffusers' Downsample2D with padding 0: pad right and bottom by one, then a stride 2 convolution.
                    string conv = $"encoder.down_blocks.{i}.downsamplers.0.conv";
                    x = F.Conv2D(x.Pad(new[] { 0, 1, 0, 1 }, 0f), w.Weight(conv + ".weight"), w.Weight(conv + ".bias"), 2, 0);
                }
            }
            x = Resnet(x, "encoder.mid_block.resnets.0");
            x = MidAttention(x, "encoder.mid_block.attentions.0");
            x = Resnet(x, "encoder.mid_block.resnets.1");
            x = Conv(w, Silu(GroupNorm(w, x, "encoder.conv_norm_out", groups, Eps)), "encoder.conv_out");
            if (w.Has("quant_conv.weight")) {
                x = Conv(w, x, "quant_conv");
            }
            return x.Narrow(1, 0, latentChannels);
        }
    }
}
