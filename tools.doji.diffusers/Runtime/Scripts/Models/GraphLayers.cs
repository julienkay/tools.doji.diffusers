using System;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The layers of the diffusers models that the builders share, on weights with the tensor names of diffusers.
    /// </summary>
    internal static class GraphLayers {

        public static FunctionalTensor Silu(FunctionalTensor x) => x * F.Sigmoid(x);

        /// <summary><c>nn.Linear</c>: <c>x @ Wᵀ + b</c>, without b when the weights have none.</summary>
        public static FunctionalTensor Linear(IWeights w, FunctionalTensor x, string name) {
            var y = w.MatMul(x, name + ".weight");
            return w.Has(name + ".bias") ? y + w.Weight(name + ".bias") : y;
        }

        /// <summary><c>nn.Conv2d</c> with the padding that keeps the size, as diffusers' convolutions have it.</summary>
        public static FunctionalTensor Conv(IWeights w, FunctionalTensor x, string name, int stride = 1) {
            int kernel = w.Shape(name + ".weight")[2];
            return F.Conv2D(x, w.Weight(name + ".weight"), w.Weight(name + ".bias"), stride, kernel / 2);
        }

        /// <summary><c>nn.LayerNorm</c> over the last dimension.</summary>
        public static FunctionalTensor LayerNorm(IWeights w, FunctionalTensor x, string name, float eps) {
            return F.LayerNorm(x, w.Weight(name + ".weight"), w.Weight(name + ".bias"), eps);
        }

        /// <summary><c>nn.GroupNorm</c> of (batch, channels, ...): the mean and variance of each group of channels.</summary>
        public static FunctionalTensor GroupNorm(IWeights w, FunctionalTensor x, string name, int groups, float eps) {
            var grouped = x.Reshape(new[] { 0, groups, -1 });
            var mean = F.ReduceMean(grouped, new[] { 2 }, true);
            var centered = grouped - mean;
            var variance = F.ReduceMean(F.Square(centered), new[] { 2 }, true);
            var normalized = (centered / F.Sqrt(variance + eps)).ReshapeLike(x);
            return normalized * Channel(w.Weight(name + ".weight")) + Channel(w.Weight(name + ".bias"));
        }

        /// <summary>A vector of channels as (1, channels, 1, 1).</summary>
        public static FunctionalTensor Channel(FunctionalTensor x) => x.Reshape(new[] { 1, -1, 1, 1 });

        /// <summary>
        /// diffusers' <c>get_timestep_embedding</c>: sin and cos of each value of <paramref name="t"/> at
        /// <paramref name="dim"/> / 2 frequencies, in a new last dimension of <paramref name="dim"/>.
        /// </summary>
        public static FunctionalTensor TimestepEmbedding(FunctionalTensor t, int dim, bool flipSinToCos, float shift) {
            int half = dim / 2;
            var frequencies = new float[half];
            for (int i = 0; i < half; i++) {
                frequencies[i] = MathF.Exp(-MathF.Log(10000f) * i / (half - shift));
            }
            var angles = t.Unsqueeze(-1) * F.Constant(new Tensor<float>(new TensorShape(half), frequencies));
            var sin = F.Sin(angles);
            var cos = F.Cos(angles);
            return F.Concat(flipSinToCos ? new[] { cos, sin } : new[] { sin, cos }, -1);
        }

        /// <summary>
        /// Multi-head attention of diffusers' <c>Attention</c>: <c>to_q</c> of <paramref name="x"/>, <c>to_k</c> and
        /// <c>to_v</c> of <paramref name="context"/>, then <c>to_out.0</c>. (batch, tokens, channels) in and out.
        /// </summary>
        public static FunctionalTensor Attention(IWeights w, FunctionalTensor x, FunctionalTensor context, string name, int heads) {
            int inner = w.Shape(name + ".to_q.weight")[0];
            int headDim = inner / heads;
            FunctionalTensor Heads(FunctionalTensor t) => t.Reshape(new[] { 0, -1, heads, headDim }).Transpose(1, 2);
            var q = Heads(Linear(w, x, name + ".to_q"));
            var k = Heads(Linear(w, context, name + ".to_k"));
            var v = Heads(Linear(w, context, name + ".to_v"));
            var attention = Doji.AI.Attention.ScaledDotProductAttention(q, k, v, null, 1f / MathF.Sqrt(headDim));
            return Linear(w, attention.Transpose(1, 2).Reshape(new[] { 0, -1, inner }), name + ".to_out.0");
        }
    }
}
