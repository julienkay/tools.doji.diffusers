using System;
using System.Linq;
using Doji.AI.Transformers;
using Doji.Gguf;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The FLUX.2 transformer and its Qwen3 text encoder from GGUF files, with the inputs and outputs of the ONNX export
    /// of <c>tools/flux2/flux2_onnx.py</c>. The tensors stay in the file until the worker needs them. Q8_0 and other
    /// quantized linear weights stay in their blocks on the device (<see cref="GgufWeights"/> of tools.doji.transformers).
    /// </summary>
    /// <remarks>
    /// The transformer file has the tensor names of Black Forest Labs (for example <c>double_blocks.0.img_attn.qkv</c>),
    /// not those of diffusers, and no config: the config comes from the shapes of the tensors.
    /// </remarks>
    internal static class Flux2Gguf {

        public const string Architecture = "flux";

        private const float Eps = 1e-6f;
        // The defaults of diffusers' Flux2Transformer2DModel, which the GGUF file does not store.
        // The rotary embedding splits each head into one equal part per axis of the (t, h, w, l) positions, as
        // axes_dims_rope (32, 32, 32, 32) of FLUX.2 does.
        private const float RopeTheta = 2000f;
        private const int Axes = 4;

        /// <summary>The config of the transformer in <paramref name="file"/>, from the shapes of its tensors.</summary>
        public static Flux2TransformerConfig Config(GgufFile file) {
            if (file.Architecture != Architecture) {
                throw new ArgumentException($"{file.Path} holds a model of architecture '{file.Architecture}', not '{Architecture}'.");
            }
            if (Flux3Gguf.IsFlux3(file)) {
                throw new ArgumentException($"{file.Path} holds a FLUX.3 transformer. Load it with {nameof(Flux3Transformer)}.{nameof(Flux3Transformer.FromSingleFile)}.");
            }
            if (file.ContainsTensor("guidance_in.in_layer.weight")) {
                throw new NotSupportedException($"{file.Path} has a guidance embedding, which is not supported yet. FLUX.2 [klein] has none.");
            }
            return new Flux2TransformerConfig {
                InChannels = checked((int)file.GetTensor("img_in.weight").Columns),
                JointAttentionDim = checked((int)file.GetTensor("txt_in.weight").Columns),
            };
        }

        /// <summary>Builds the transformer of <paramref name="file"/>.</summary>
        public static ModelFile BuildTransformer(GgufFile file) {
            var config = Config(file);
            int inner = checked((int)file.GetTensor("img_in.weight").Rows);
            int headDim = checked((int)file.GetTensor("double_blocks.0.img_attn.norm.query_norm.scale").ElementCount);
            int heads = inner / headDim;
            int mlp = checked((int)file.GetTensor("double_blocks.0.img_mlp.2.weight").Columns);
            int timeChannels = checked((int)file.GetTensor("time_in.in_layer.weight").Columns);
            int doubleBlocks = Count(file, "double_blocks.{0}.img_attn.qkv.weight");
            int singleBlocks = Count(file, "single_blocks.{0}.linear1.weight");
            if (headDim % (2 * Axes) != 0) {
                throw new NotSupportedException($"{file.Path} has attention heads of {headDim} values, which is not a multiple of {2 * Axes}.");
            }

            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var img = graph.AddInput<float>(new DynamicTensorShape(1, -1, config.InChannels), "hidden_states");
            var txt = graph.AddInput<float>(new DynamicTensorShape(1, -1, config.JointAttentionDim), "encoder_hidden_states");
            var timestep = graph.AddInput<float>(new DynamicTensorShape(1), "timestep");
            var imgIds = graph.AddInput<int>(new DynamicTensorShape(1, -1, 4), "img_ids");
            var txtIds = graph.AddInput<int>(new DynamicTensorShape(1, -1, 4), "txt_ids");

            var ones = F.Constant(new Tensor<float>(new TensorShape(inner), Enumerable.Repeat(1f, inner).ToArray()));
            var zeros = F.Constant(new Tensor<float>(new TensorShape(inner), new float[inner]));
            FunctionalTensor Norm(FunctionalTensor x) => F.LayerNorm(x, ones, zeros, Eps);
            FunctionalTensor Modulate(FunctionalTensor x, FunctionalTensor shift, FunctionalTensor scale) => Norm(x) * (scale + 1f) + shift;

            // diffusers: timestep * 1000, Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0), TimestepEmbedding.
            int half = timeChannels / 2;
            var exponents = Enumerable.Range(0, half).Select(i => MathF.Exp(-MathF.Log(10000f) * i / half)).ToArray();
            var angles = (timestep * 1000f).Unsqueeze(-1) * F.Constant(new Tensor<float>(new TensorShape(1, half), exponents));
            var temb = F.Concat(new[] { F.Cos(angles), F.Sin(angles) }, -1);
            temb = w.MatMul(Silu(w.MatMul(temb, "time_in.in_layer.weight")), "time_in.out_layer.weight");

            // Flux2Modulation: shift, scale, gate per set, the same for all tokens: (1, 1, inner) each.
            var tembAct = Silu(temb);
            FunctionalTensor[] Modulation(string name, int sets) {
                var mod = w.MatMul(tembAct, name).Unsqueeze(1);
                return Enumerable.Range(0, 3 * sets).Select(i => mod[.., .., (i * inner)..((i + 1) * inner)]).ToArray();
            }
            var modImg = Modulation("double_stream_modulation_img.lin.weight", 2);
            var modTxt = Modulation("double_stream_modulation_txt.lin.weight", 2);
            var modSingle = Modulation("single_stream_modulation.lin.weight", 1);

            img = w.MatMul(img, "img_in.weight");
            txt = w.MatMul(txt, "txt_in.weight");

            var (imgCos, imgSin) = Rope(imgIds, headDim);
            var (txtCos, txtSin) = Rope(txtIds, headDim);
            FunctionalTensor ApplyRope(FunctionalTensor x, FunctionalTensor cos, FunctionalTensor sin) {
                // diffusers' apply_rotary_emb with interleaved pairs: (x0, x1) of each pair becomes (-x1, x0).
                var pair = x.Reshape(new[] { 1, heads, -1, headDim / 2, 2 });
                var turned = F.Concat(new[] { -pair[.., .., .., .., 1..], pair[.., .., .., .., ..1] }, -1).Reshape(new[] { 1, heads, -1, headDim });
                return x * cos + turned * sin;
            }
            // (1, tokens, 3 * inner) to query, key and value of (1, heads, tokens, headDim), with QK norm and rotary embedding.
            (FunctionalTensor, FunctionalTensor, FunctionalTensor) Qkv(FunctionalTensor qkv, string norm, FunctionalTensor cos, FunctionalTensor sin) {
                FunctionalTensor Heads(int i) => qkv[.., .., (i * inner)..((i + 1) * inner)].Reshape(new[] { 1, -1, heads, headDim });
                var q = F.RMSNorm(Heads(0), w.Weight(norm + ".query_norm.scale"), Eps).Transpose(1, 2);
                var k = F.RMSNorm(Heads(1), w.Weight(norm + ".key_norm.scale"), Eps).Transpose(1, 2);
                return (ApplyRope(q, cos, sin), ApplyRope(k, cos, sin), Heads(2).Transpose(1, 2));
            }
            // The text and the image tokens attend to the keys of both, text first. Each stream keeps its own
            // tensor, so no layer needs the number of text tokens.
            float attentionScale = 1f / MathF.Sqrt(headDim);
            (FunctionalTensor, FunctionalTensor) Joint((FunctionalTensor q, FunctionalTensor k, FunctionalTensor v) t, (FunctionalTensor q, FunctionalTensor k, FunctionalTensor v) i) {
                var keys = F.Concat(new[] { t.k, i.k }, 2);
                var values = F.Concat(new[] { t.v, i.v }, 2);
                FunctionalTensor Run(FunctionalTensor q) => Doji.AI.Attention.ScaledDotProductAttention(q, keys, values, null, attentionScale)
                    .Transpose(1, 2).Reshape(new[] { 1, -1, inner });
                return (Run(t.q), Run(i.q));
            }
            FunctionalTensor SwiGlu(FunctionalTensor x, int size) => Silu(x[.., .., ..size]) * x[.., .., size..];

            for (int b = 0; b < doubleBlocks; b++) {
                string p = $"double_blocks.{b}.";
                var imgQkv = Qkv(w.MatMul(Modulate(img, modImg[0], modImg[1]), p + "img_attn.qkv.weight"), p + "img_attn.norm", imgCos, imgSin);
                var txtQkv = Qkv(w.MatMul(Modulate(txt, modTxt[0], modTxt[1]), p + "txt_attn.qkv.weight"), p + "txt_attn.norm", txtCos, txtSin);
                var (txtAttn, imgAttn) = Joint(txtQkv, imgQkv);
                img += modImg[2] * w.MatMul(imgAttn, p + "img_attn.proj.weight");
                img += modImg[5] * w.MatMul(SwiGlu(w.MatMul(Modulate(img, modImg[3], modImg[4]), p + "img_mlp.0.weight"), mlp), p + "img_mlp.2.weight");
                txt += modTxt[2] * w.MatMul(txtAttn, p + "txt_attn.proj.weight");
                txt += modTxt[5] * w.MatMul(SwiGlu(w.MatMul(Modulate(txt, modTxt[3], modTxt[4]), p + "txt_mlp.0.weight"), mlp), p + "txt_mlp.2.weight");
            }

            for (int b = 0; b < singleBlocks; b++) {
                string p = $"single_blocks.{b}.";
                // The parallel block of diffusers' Flux2SingleTransformerBlock: linear1 gives the query, key and
                // value and the MLP input, linear2 reads the attention output and the MLP output.
                var imgIn = w.MatMul(Modulate(img, modSingle[0], modSingle[1]), p + "linear1.weight");
                var txtIn = w.MatMul(Modulate(txt, modSingle[0], modSingle[1]), p + "linear1.weight");
                var (txtAttn, imgAttn) = Joint(Qkv(txtIn, p + "norm", txtCos, txtSin), Qkv(imgIn, p + "norm", imgCos, imgSin));
                FunctionalTensor Out(FunctionalTensor attn, FunctionalTensor x) =>
                    modSingle[2] * w.MatMul(F.Concat(new[] { attn, SwiGlu(x[.., .., (3 * inner)..], mlp) }, -1), p + "linear2.weight");
                img += Out(imgAttn, imgIn);
                txt += Out(txtAttn, txtIn);
            }

            // BFL's final_layer.adaLN_modulation holds shift, then scale; diffusers' norm_out swaps them.
            var final = w.MatMul(tembAct, "final_layer.adaLN_modulation.1.weight").Unsqueeze(1);
            img = Modulate(img, final[.., .., ..inner], final[.., .., inner..]);
            graph.AddOutput(w.MatMul(img, "final_layer.linear.weight"), "out_sample");
            return w.Compile();
        }

        /// <summary>
        /// Builds the text encoder of FLUX.2 [klein] from the Qwen3 model in <paramref name="file"/>: the hidden states
        /// of <paramref name="outLayers"/>, concatenated per token, as diffusers' <c>_get_qwen3_prompt_embeds</c>
        /// stacks them. No layer after the last of them runs.
        /// </summary>
        public static ModelFile BuildTextEncoder(GgufFile file, int[] outLayers) {
            var config = LlamaGguf.Config(file);
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var inputIds = graph.AddInput<int>(new DynamicTensorShape(1, -1), "input_ids");
            var attentionMask = graph.AddInput<int>(new DynamicTensorShape(1, -1), "attention_mask");
            var hiddenStates = LlamaGguf.HiddenStates(w, config, inputIds, attentionMask, Enumerable.Max(outLayers));
            graph.AddOutput(F.Concat(outLayers.Select(k => hiddenStates[k]).ToArray(), -1), "prompt_embeds");
            return w.Compile();
        }

        /// <summary>
        /// diffusers' Flux2PosEmbed: per axis of the (t, h, w, l) positions, the rotary embedding of
        /// <c>get_1d_rotary_pos_embed</c> with interleaved pairs. cos and sin are (1, 1, tokens, headDim).
        /// </summary>
        private static (FunctionalTensor, FunctionalTensor) Rope(FunctionalTensor ids, int headDim) {
            int dim = headDim / Axes;
            var frequencies = new float[headDim / 2];
            for (int axis = 0; axis < Axes; axis++) {
                for (int i = 0; i < dim / 2; i++) {
                    frequencies[axis * dim / 2 + i] = 1f / MathF.Pow(RopeTheta, 2f * i / dim);
                }
            }
            var perAxis = F.Constant(new Tensor<float>(new TensorShape(Axes, dim / 2), frequencies));
            var angles = (ids.Float().Unsqueeze(-1) * perAxis).Reshape(new[] { 1, -1, headDim / 2 });
            var pairs = F.Concat(new[] { angles.Unsqueeze(-1), angles.Unsqueeze(-1) }, -1).Reshape(new[] { 1, -1, headDim }).Unsqueeze(1);
            return (F.Cos(pairs), F.Sin(pairs));
        }

        private static int Count(GgufFile file, string format) {
            int count = 0;
            while (file.ContainsTensor(string.Format(format, count))) {
                count++;
            }
            return count;
        }

        private static FunctionalTensor Silu(FunctionalTensor x) => x * F.Sigmoid(x);
    }
}
