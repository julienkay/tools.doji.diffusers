using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;
using static Doji.AI.Diffusers.GraphLayers;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// diffusers' <c>ControlNetModel</c>, from weights with the tensor names of diffusers. It takes the inputs of the
    /// UNet (<see cref="UnetGraph"/>) and <c>controlnet_cond</c>, the conditioning image (batch, 3, 8 h, 8 w). Its
    /// outputs are the residuals the UNet adds, before <c>conditioning_scale</c>: <c>down_block_res_sample_{i}</c>
    /// for each skip connection, then <c>mid_block_res_sample</c>.
    /// </summary>
    internal static class ControlNetGraph {

        public static ModelFile Build(IWeights w, FunctionalGraph graph, ControlNetConfig config) {
            var unet = new UnetBlocks(w, graph, config);
            var cond = graph.AddInput<float>(new DynamicTensorShape(-1, config.ConditioningChannels ?? 3, -1, -1), "controlnet_cond");
            if (config.ControlnetConditioningChannelOrder == "bgr") {
                cond = F.Concat(new[] { cond.Narrow(1, 2, 1), cond.Narrow(1, 1, 1), cond.Narrow(1, 0, 1) }, 1);
            }

            var (hidden, skips) = unet.Down(unet.ConvIn() + ConditioningEmbedding(w, cond));
            hidden = unet.Mid(hidden);

            for (int i = 0; i < skips.Count; i++) {
                graph.AddOutput(Pool(Conv(w, skips[i], $"controlnet_down_blocks.{i}"), config), $"down_block_res_sample_{i}");
            }
            graph.AddOutput(Pool(Conv(w, hidden, "controlnet_mid_block"), config), "mid_block_res_sample");
            return w.Compile();
        }

        /// <summary>
        /// diffusers' <c>ControlNetConditioningEmbedding</c>: convolutions with silu, every second one with stride 2,
        /// from the image to the size of the latents.
        /// </summary>
        private static FunctionalTensor ConditioningEmbedding(IWeights w, FunctionalTensor cond) {
            const string name = "controlnet_cond_embedding";
            var x = Silu(Conv(w, cond, name + ".conv_in"));
            int blocks = VaeDecoderGraph.Count(w, name + ".blocks.{0}.weight");
            for (int i = 0; i < blocks; i++) {
                x = Silu(Conv(w, x, $"{name}.blocks.{i}", stride: i % 2 == 1 ? 2 : 1));
            }
            return Conv(w, x, name + ".conv_out");
        }

        /// <summary>The mean over the image of a residual for a ControlNet with <c>global_pool_conditions</c>.</summary>
        private static FunctionalTensor Pool(FunctionalTensor x, ControlNetConfig config) {
            return config.GlobalPoolConditions ? F.ReduceMean(x, new[] { 2, 3 }, true) : x;
        }
    }
}
