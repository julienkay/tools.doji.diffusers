using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;
using static Doji.AI.Diffusers.GraphLayers;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// diffusers' <c>UNet2DConditionModel</c> of Stable Diffusion 1, 2 and XL, from weights with the tensor names of
    /// diffusers, with the inputs and outputs of the ONNX exports: <c>sample</c>, <c>timestep</c> (float, one per
    /// sample), <c>encoder_hidden_states</c>, and for SDXL <c>text_embeds</c> and <c>time_ids</c>; out
    /// <c>out_sample</c>.
    /// </summary>
    internal static class UnetGraph {

        // The defaults of diffusers' Transformer2DModel and BasicTransformerBlock.
        private const float TransformerNormEps = 1e-6f;
        private const float LayerNormEps = 1e-5f;

        public static ModelFile Build(IWeights w, FunctionalGraph graph, UnetConfig config) {
            int[] blockOut = config.BlockOutChannels.Select(c => c.Value).ToArray();
            int blocks = blockOut.Length;
            int layers = config.LayersPerBlock ?? 2;
            int groups = config.NormNumGroups ?? 32;
            float eps = config.NormEps > 0 ? (float)config.NormEps : 1e-5f;
            int? headCount = config.NumAttentionHeads switch { long n => (int)n, int n => n, _ => null };
            int[] heads = PerBlock(headCount != null ? new[] { headCount } : null, blocks)
                ?? PerBlock(config.AttentionHeadDim, blocks) ?? Enumerable.Repeat(8, blocks).ToArray();
            int[] transformerLayers = PerBlock(config.TransformerLayersPerBlock, blocks) ?? Enumerable.Repeat(1, blocks).ToArray();
            bool flip = config.FlipSinToCos ?? true;
            float shift = config.FreqShift ?? 0;
            bool textTime = config.AdditionEmbedType == "text_time";
            if (config.ClassEmbedType != null || config.TimeCondProjDim != null || (config.AdditionEmbedType != null && !textTime)) {
                throw new NotSupportedException("This UNet has class, time condition or addition embeddings other than SDXL's, which are not supported.");
            }

            var sample = graph.AddInput<float>(new DynamicTensorShape(-1, config.InChannels ?? 4, -1, -1), "sample");
            var timestep = graph.AddInput<float>(new DynamicTensorShape(-1), "timestep");
            var context = graph.AddInput<float>(new DynamicTensorShape(-1, -1, config.CrossAttentionDim ?? 768), "encoder_hidden_states");
            FunctionalTensor textEmbeds = null, timeIds = null;
            if (textTime) {
                textEmbeds = graph.AddInput<float>(new DynamicTensorShape(-1, -1), "text_embeds");
                timeIds = graph.AddInput<float>(new DynamicTensorShape(-1, -1), "time_ids");
            }

            var temb = TimestepEmbedding(timestep, blockOut[0], flip, shift);
            temb = Linear(w, Silu(Linear(w, temb, "time_embedding.linear_1")), "time_embedding.linear_2");
            if (textTime) {
                // diffusers: add_time_proj of each of the time ids, after the pooled text embeddings.
                int dim = config.AdditionTimeEmbedDim ?? 256;
                var times = TimestepEmbedding(timeIds, dim, flip, shift).Reshape(new[] { 0, -1 });
                var added = F.Concat(new[] { textEmbeds, times }, 1);
                temb += Linear(w, Silu(Linear(w, added, "add_embedding.linear_1")), "add_embedding.linear_2");
            }
            var embedding = Silu(temb);

            FunctionalTensor Resnet(FunctionalTensor x, string name) {
                var h = Conv(w, Silu(GroupNorm(w, x, name + ".norm1", groups, eps)), name + ".conv1");
                h += Channel4(Linear(w, embedding, name + ".time_emb_proj"));
                h = Conv(w, Silu(GroupNorm(w, h, name + ".norm2", groups, eps)), name + ".conv2");
                var shortcut = w.Has(name + ".conv_shortcut.weight") ? Conv(w, x, name + ".conv_shortcut") : x;
                return shortcut + h;
            }

            // Transformer2DModel: proj_in, the transformer blocks over the tokens of the image, proj_out. A 1x1
            // convolution and a linear projection are the same product, so both take Linear.
            FunctionalTensor Transformer(FunctionalTensor x, string name, int count, int headCount) {
                var tokens = GroupNorm(w, x, name + ".norm", groups, TransformerNormEps).Reshape(new[] { 0, 0, -1 }).Transpose(1, 2);
                var h = Linear(w, tokens, name + ".proj_in");
                for (int i = 0; i < count; i++) {
                    string block = $"{name}.transformer_blocks.{i}";
                    var n = LayerNorm(w, h, block + ".norm1", LayerNormEps);
                    h += Attention(w, n, n, block + ".attn1", headCount);
                    h += Attention(w, LayerNorm(w, h, block + ".norm2", LayerNormEps), context, block + ".attn2", headCount);
                    // GEGLU feed-forward.
                    var projected = Linear(w, LayerNorm(w, h, block + ".norm3", LayerNormEps), block + ".ff.net.0.proj");
                    int inner = w.Shape(block + ".ff.net.0.proj.weight")[0] / 2;
                    var gated = projected.Narrow(-1, 0, inner) * F.Gelu(projected.Narrow(-1, inner, inner));
                    h += Linear(w, gated, block + ".ff.net.2");
                }
                return x + Linear(w, h, name + ".proj_out").Transpose(1, 2).ReshapeLike(x);
            }

            var hidden = Conv(w, sample, "conv_in");
            var skips = new Stack<FunctionalTensor>();
            skips.Push(hidden);
            for (int b = 0; b < blocks; b++) {
                bool cross = HasAttention(config.DownBlockTypes[b]);
                for (int l = 0; l < layers; l++) {
                    hidden = Resnet(hidden, $"down_blocks.{b}.resnets.{l}");
                    if (cross) {
                        hidden = Transformer(hidden, $"down_blocks.{b}.attentions.{l}", transformerLayers[b], heads[b]);
                    }
                    skips.Push(hidden);
                }
                if (b < blocks - 1) {
                    hidden = Conv(w, hidden, $"down_blocks.{b}.downsamplers.0.conv", stride: 2);
                    skips.Push(hidden);
                }
            }

            hidden = Resnet(hidden, "mid_block.resnets.0");
            if (w.Has("mid_block.attentions.0.proj_in.weight")) {
                hidden = Transformer(hidden, "mid_block.attentions.0", transformerLayers[blocks - 1], heads[blocks - 1]);
            }
            hidden = Resnet(hidden, "mid_block.resnets.1");

            for (int b = 0; b < blocks; b++) {
                int down = blocks - 1 - b;
                bool cross = HasAttention(config.UpBlockTypes[b]);
                for (int l = 0; l <= layers; l++) {
                    hidden = Resnet(F.Concat(new[] { hidden, skips.Pop() }, 1), $"up_blocks.{b}.resnets.{l}");
                    if (cross) {
                        hidden = Transformer(hidden, $"up_blocks.{b}.attentions.{l}", transformerLayers[down], heads[down]);
                    }
                }
                if (b < blocks - 1) {
                    hidden = Conv(w, F.Interpolate(hidden, scaleFactor: new[] { 2f, 2f }), $"up_blocks.{b}.upsamplers.0.conv");
                }
            }

            hidden = Conv(w, Silu(GroupNorm(w, hidden, "conv_norm_out", groups, eps)), "conv_out");
            graph.AddOutput(hidden, "out_sample");
            return w.Compile();
        }

        /// <summary>Whether the block of type <paramref name="type"/> has attentions.</summary>
        public static bool HasAttention(string type) => type.StartsWith("CrossAttn", StringComparison.Ordinal);

        /// <summary>(batch, channels) as (batch, channels, 1, 1).</summary>
        private static FunctionalTensor Channel4(FunctionalTensor x) => x.Unsqueeze(-1).Unsqueeze(-1);

        /// <summary>A config value that is one number for all blocks or one per block.</summary>
        private static int[] PerBlock(int?[] values, int blocks) {
            if (values == null || values.Length == 0 || values[0] == null) {
                return null;
            }
            return values.Length == 1 ? Enumerable.Repeat(values[0].Value, blocks).ToArray() : values.Select(v => v.Value).ToArray();
        }
    }
}
