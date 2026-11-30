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
    /// <c>out_sample</c>. A UNet for a ControlNet also takes the residuals of the ControlNet:
    /// <c>down_block_additional_residual_{i}</c> and <c>mid_block_additional_residual</c>.
    /// </summary>
    internal static class UnetGraph {

        public static ModelFile Build(IWeights w, FunctionalGraph graph, UnetConfig config, bool controlnetResiduals = false) {
            var unet = new UnetBlocks(w, graph, config);
            // All inputs before the first layer: the compiled model numbers its inputs by their order in the graph.
            FunctionalTensor[] downResiduals = null;
            FunctionalTensor midResidual = null;
            if (controlnetResiduals) {
                downResiduals = Enumerable.Range(0, SkipCount(config))
                    .Select(i => graph.AddInput<float>(new DynamicTensorShape(-1, -1, -1, -1), $"down_block_additional_residual_{i}"))
                    .ToArray();
                midResidual = graph.AddInput<float>(new DynamicTensorShape(-1, -1, -1, -1), "mid_block_additional_residual");
            }
            var (hidden, skips) = unet.Down(unet.ConvIn());
            if (controlnetResiduals) {
                // diffusers: the ControlNet residuals are added to each skip connection and to the mid block output.
                for (int i = 0; i < skips.Count; i++) {
                    skips[i] += downResiduals[i];
                }
            }
            hidden = unet.Mid(hidden);
            if (controlnetResiduals) {
                hidden += midResidual;
            }
            graph.AddOutput(unet.UpAndOut(hidden, skips), "out_sample");
            return w.Compile();
        }

        /// <summary>The number of skip connections of a UNet: the residuals a ControlNet adds.</summary>
        public static int SkipCount(UnetConfig config) {
            int blocks = config.BlockOutChannels.Length;
            return 1 + blocks * (config.LayersPerBlock ?? 2) + blocks - 1;
        }

        /// <summary>Whether the block of type <paramref name="type"/> has attentions.</summary>
        public static bool HasAttention(string type) => type.StartsWith("CrossAttn", StringComparison.Ordinal);
    }

    /// <summary>
    /// The blocks of diffusers' <c>UNet2DConditionModel</c>, which <c>ControlNetModel</c> shares up to its mid block:
    /// the inputs and the time embedding, the down blocks, the mid block and the up blocks.
    /// </summary>
    internal sealed class UnetBlocks {

        // The defaults of diffusers' Transformer2DModel and BasicTransformerBlock.
        private const float TransformerNormEps = 1e-6f;
        private const float LayerNormEps = 1e-5f;

        private readonly IWeights w;
        private readonly UnetConfig _config;
        private readonly int[] _blockOut;
        private readonly int _blocks, _layers, _groups;
        private readonly float _eps;
        private readonly int[] _heads, _transformerLayers;

        public FunctionalTensor Sample { get; }
        public FunctionalTensor Context { get; }
        private readonly FunctionalTensor _timestep, _textEmbeds, _timeIds;
        private FunctionalTensor _embedding;

        /// <summary>
        /// silu of the time embedding (with SDXL's added embedding), which each resnet projects. Built at its first
        /// use, so a model can add more inputs after the constructor and before its first layer.
        /// </summary>
        private FunctionalTensor Embedding => _embedding ??= TimeEmbedding();

        public UnetBlocks(IWeights weights, FunctionalGraph graph, UnetConfig config) {
            w = weights;
            _config = config;
            _blockOut = config.BlockOutChannels.Select(c => c.Value).ToArray();
            _blocks = _blockOut.Length;
            _layers = config.LayersPerBlock ?? 2;
            _groups = config.NormNumGroups ?? 32;
            _eps = config.NormEps > 0 ? (float)config.NormEps : 1e-5f;
            int? headCount = config.NumAttentionHeads switch { long n => (int)n, int n => n, _ => null };
            _heads = PerBlock(headCount != null ? new[] { headCount } : null, _blocks)
                ?? PerBlock(config.AttentionHeadDim, _blocks) ?? Enumerable.Repeat(8, _blocks).ToArray();
            _transformerLayers = PerBlock(config.TransformerLayersPerBlock, _blocks) ?? Enumerable.Repeat(1, _blocks).ToArray();
            bool textTime = config.AdditionEmbedType == "text_time";
            if (config.ClassEmbedType != null || config.TimeCondProjDim != null || (config.AdditionEmbedType != null && !textTime)) {
                throw new NotSupportedException("This UNet has class, time condition or addition embeddings other than SDXL's, which are not supported.");
            }

            Sample = graph.AddInput<float>(new DynamicTensorShape(-1, config.InChannels ?? 4, -1, -1), "sample");
            _timestep = graph.AddInput<float>(new DynamicTensorShape(-1), "timestep");
            Context = graph.AddInput<float>(new DynamicTensorShape(-1, -1, config.CrossAttentionDim ?? 768), "encoder_hidden_states");
            if (textTime) {
                _textEmbeds = graph.AddInput<float>(new DynamicTensorShape(-1, -1), "text_embeds");
                _timeIds = graph.AddInput<float>(new DynamicTensorShape(-1, -1), "time_ids");
            }
        }

        private FunctionalTensor TimeEmbedding() {
            bool flip = _config.FlipSinToCos ?? true;
            float shift = _config.FreqShift ?? 0;
            var temb = TimestepEmbedding(_timestep, _blockOut[0], flip, shift);
            temb = Linear(w, Silu(Linear(w, temb, "time_embedding.linear_1")), "time_embedding.linear_2");
            if (_textEmbeds != null) {
                // diffusers: add_time_proj of each of the time ids, after the pooled text embeddings.
                int dim = _config.AdditionTimeEmbedDim ?? 256;
                var times = TimestepEmbedding(_timeIds, dim, flip, shift).Reshape(new[] { 0, -1 });
                var added = F.Concat(new[] { _textEmbeds, times }, 1);
                temb += Linear(w, Silu(Linear(w, added, "add_embedding.linear_1")), "add_embedding.linear_2");
            }
            return Silu(temb);
        }

        private FunctionalTensor Resnet(FunctionalTensor x, string name) {
            var h = Conv(w, Silu(GroupNorm(w, x, name + ".norm1", _groups, _eps)), name + ".conv1");
            h += Channel4(Linear(w, Embedding, name + ".time_emb_proj"));
            h = Conv(w, Silu(GroupNorm(w, h, name + ".norm2", _groups, _eps)), name + ".conv2");
            var shortcut = w.Has(name + ".conv_shortcut.weight") ? Conv(w, x, name + ".conv_shortcut") : x;
            return shortcut + h;
        }

        // Transformer2DModel: proj_in, the transformer blocks over the tokens of the image, proj_out. A 1x1
        // convolution and a linear projection are the same product, so both take Linear.
        private FunctionalTensor Transformer(FunctionalTensor x, string name, int count, int headCount) {
            var tokens = GroupNorm(w, x, name + ".norm", _groups, TransformerNormEps).Reshape(new[] { 0, 0, -1 }).Transpose(1, 2);
            var h = Linear(w, tokens, name + ".proj_in");
            for (int i = 0; i < count; i++) {
                string block = $"{name}.transformer_blocks.{i}";
                var n = LayerNorm(w, h, block + ".norm1", LayerNormEps);
                h += Attention(w, n, n, block + ".attn1", headCount);
                h += Attention(w, LayerNorm(w, h, block + ".norm2", LayerNormEps), Context, block + ".attn2", headCount);
                // GEGLU feed-forward.
                var projected = Linear(w, LayerNorm(w, h, block + ".norm3", LayerNormEps), block + ".ff.net.0.proj");
                int inner = w.Shape(block + ".ff.net.0.proj.weight")[0] / 2;
                var gated = projected.Narrow(-1, 0, inner) * F.Gelu(projected.Narrow(-1, inner, inner));
                h += Linear(w, gated, block + ".ff.net.2");
            }
            return x + Linear(w, h, name + ".proj_out").Transpose(1, 2).ReshapeLike(x);
        }

        public FunctionalTensor ConvIn() => Conv(w, Sample, "conv_in");

        /// <summary>The down blocks: the output and the skip connections, from the input of the first block on.</summary>
        public (FunctionalTensor Hidden, List<FunctionalTensor> Skips) Down(FunctionalTensor hidden) {
            var skips = new List<FunctionalTensor> { hidden };
            for (int b = 0; b < _blocks; b++) {
                bool cross = UnetGraph.HasAttention(_config.DownBlockTypes[b]);
                for (int l = 0; l < _layers; l++) {
                    hidden = Resnet(hidden, $"down_blocks.{b}.resnets.{l}");
                    if (cross) {
                        hidden = Transformer(hidden, $"down_blocks.{b}.attentions.{l}", _transformerLayers[b], _heads[b]);
                    }
                    skips.Add(hidden);
                }
                if (b < _blocks - 1) {
                    hidden = Conv(w, hidden, $"down_blocks.{b}.downsamplers.0.conv", stride: 2);
                    skips.Add(hidden);
                }
            }
            return (hidden, skips);
        }

        public FunctionalTensor Mid(FunctionalTensor hidden) {
            hidden = Resnet(hidden, "mid_block.resnets.0");
            if (w.Has("mid_block.attentions.0.proj_in.weight")) {
                hidden = Transformer(hidden, "mid_block.attentions.0", _transformerLayers[_blocks - 1], _heads[_blocks - 1]);
            }
            return Resnet(hidden, "mid_block.resnets.1");
        }

        /// <summary>The up blocks, which take the skip connections from the last, then the output convolution.</summary>
        public FunctionalTensor UpAndOut(FunctionalTensor hidden, List<FunctionalTensor> skips) {
            var stack = new Stack<FunctionalTensor>(skips);
            for (int b = 0; b < _blocks; b++) {
                int down = _blocks - 1 - b;
                bool cross = UnetGraph.HasAttention(_config.UpBlockTypes[b]);
                for (int l = 0; l <= _layers; l++) {
                    hidden = Resnet(F.Concat(new[] { hidden, stack.Pop() }, 1), $"up_blocks.{b}.resnets.{l}");
                    if (cross) {
                        hidden = Transformer(hidden, $"up_blocks.{b}.attentions.{l}", _transformerLayers[down], _heads[down]);
                    }
                }
                if (b < _blocks - 1) {
                    hidden = Conv(w, UpsampleLike(hidden, stack.Peek()), $"up_blocks.{b}.upsamplers.0.conv");
                }
            }
            return Conv(w, Silu(GroupNorm(w, hidden, "conv_norm_out", _groups, _eps)), "conv_out");
        }

        /// <summary>
        /// Nearest upsampling by 2 to the height and width of <paramref name="like"/>, as diffusers' <c>Upsample2D</c>
        /// with <c>upsample_size</c> for latents whose size is not a multiple of the downsampling factor: a skip of
        /// size 2n - 1 takes the first 2n - 1 rows of the doubled input, which is what interpolate to that size picks.
        /// </summary>
        private static FunctionalTensor UpsampleLike(FunctionalTensor x, FunctionalTensor like) {
            return x.IndexSelect(2, HalfIndices(like, 2)).IndexSelect(3, HalfIndices(like, 3));
        }

        /// <summary>i / 2 for each index i of axis <paramref name="dim"/> of <paramref name="like"/>.</summary>
        private static FunctionalTensor HalfIndices(FunctionalTensor like, int dim) {
            var line = like;
            for (int d = 0; d < 4; d++) {
                if (d != dim) {
                    line = line.Narrow(d, 0, 1);
                }
            }
            var index = F.CumSum(F.OnesLike(line.Reshape(new[] { -1 })), 0) - 1;
            return F.Floor(index.Float() * 0.5f).Int();
        }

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
