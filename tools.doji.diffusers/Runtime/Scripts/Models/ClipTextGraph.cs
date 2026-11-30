using System;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The CLIP text encoders of transformers, <c>CLIPTextModel</c> and <c>CLIPTextModelWithProjection</c>, from weights
    /// with the tensor names of transformers. The input is <c>input_ids</c>. The outputs keep the order the pipelines
    /// read from the ONNX exports: <c>text_embeds</c> (with projection only), <c>last_hidden_state</c>, then the hidden
    /// states of the last two layers, so output -2 is the second-to-last layer that SDXL reads.
    /// </summary>
    internal static class ClipTextGraph {

        public static ModelFile Build(IWeights w, FunctionalGraph graph, TextEncoderConfig config, bool withProjection) {
            int hidden = config.HiddenSize;
            int heads = config.NumAttentionHeads;
            int headDim = hidden / heads;
            float eps = (float)(config.LayerNormEps > 0 ? config.LayerNormEps : 1e-5);
            const string m = "text_model.";

            var ids = graph.AddInput<int>(new DynamicTensorShape(-1, -1), "input_ids");
            // The positions 0, 1, ... of the tokens.
            var positions = F.CumSum(F.OnesLike(ids), 1) - 1;
            var x = w.Embedding(m + "embeddings.token_embedding.weight", ids) + w.Embedding(m + "embeddings.position_embedding.weight", positions);

            // Causal mask: a token sees itself and the tokens before it.
            var mask = (F.Greater(positions.Unsqueeze(1), positions.Unsqueeze(2)).Float() * -1e9f).Unsqueeze(1);

            FunctionalTensor Linear(FunctionalTensor t, string name) => w.MatMul(t, name + ".weight") + w.Weight(name + ".bias");
            FunctionalTensor Norm(FunctionalTensor t, string name) => F.LayerNorm(t, w.Weight(name + ".weight"), w.Weight(name + ".bias"), eps);
            FunctionalTensor Activation(FunctionalTensor t) => config.HiddenAct == "quick_gelu" ? t * F.Sigmoid(t * 1.702f) : F.Gelu(t);
            FunctionalTensor Heads(FunctionalTensor t) => t.Reshape(new[] { 0, -1, heads, headDim }).Transpose(1, 2);

            FunctionalTensor penultimate = x;
            for (int i = 0; i < config.NumHiddenLayers; i++) {
                string layer = $"{m}encoder.layers.{i}.";
                penultimate = x;
                var h = Norm(x, layer + "layer_norm1");
                FunctionalTensor q, k, v;
                if (w.Has(layer + "self_attn.q_proj.weight")) {
                    q = Linear(h, layer + "self_attn.q_proj");
                    k = Linear(h, layer + "self_attn.k_proj");
                    v = Linear(h, layer + "self_attn.v_proj");
                } else {
                    // OpenCLIP: q, k and v in one tensor.
                    var qkv = Linear(h, layer + "self_attn.in_proj");
                    q = qkv.Narrow(-1, 0, hidden);
                    k = qkv.Narrow(-1, hidden, hidden);
                    v = qkv.Narrow(-1, 2 * hidden, hidden);
                }
                var attention = Attention.ScaledDotProductAttention(Heads(q), Heads(k), Heads(v), mask, 1f / MathF.Sqrt(headDim));
                x += Linear(attention.Transpose(1, 2).Reshape(new[] { 0, -1, hidden }), layer + "self_attn.out_proj");
                x += Linear(Activation(Linear(Norm(x, layer + "layer_norm2"), layer + "mlp.fc1")), layer + "mlp.fc2");
            }
            var last = Norm(x, m + "final_layer_norm");

            if (withProjection) {
                // transformers: the hidden state at the end of the text. The configs of Stable Diffusion have
                // eos_token_id 2, for which the end is the highest token id, the eos token of the CLIP vocabulary.
                if (config.EosTokenId != 2) {
                    throw new NotSupportedException($"A CLIP text encoder with eos_token_id {config.EosTokenId} is not supported; the configs of Stable Diffusion have 2.");
                }
                var end = F.ArgMax(ids, 1).Reshape(new[] { -1, 1, 1 }).BroadcastTo(new[] { 1, 1, hidden });
                var pooled = last.Gather(1, end).Reshape(new[] { -1, hidden });
                graph.AddOutput(w.MatMul(pooled, "text_projection.weight"), "text_embeds");
            }
            graph.AddOutput(last, "last_hidden_state");
            graph.AddOutput(penultimate, "hidden_states_penultimate");
            graph.AddOutput(x, "hidden_states_last");
            return w.Compile();
        }
    }
}
