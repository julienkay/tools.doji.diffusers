using System;
using System.Linq;
using Doji.AI.Transformers;
using Doji.Gguf;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The FLUX.3 transformer, diffusers' <c>Flux3Transformer2DModel</c>, and its Qwen3-VL text encoder from GGUF
    /// files. The tensors stay in the file until the worker needs them. Quantized linear weights stay in their blocks
    /// on the device (<see cref="GgufWeights"/> of tools.doji.transformers).
    /// </summary>
    /// <remarks>
    /// The transformer file has the tensor names of Black Forest Labs (for example <c>single_blocks.0.q_proj</c>),
    /// with or without the prefix <c>model.diffusion_model.</c>, and no config: the config comes from the shapes of
    /// the tensors. Only text-to-image runs: the blocks of the reference images (<c>content_mode_blocks.image_cond</c>)
    /// are never read.
    /// </remarks>
    internal static class Flux3Gguf {

        private const float Eps = 1e-6f;
        // The defaults of diffusers' Flux3Transformer2DModel, which the GGUF file does not store: theta 10000, and
        // one equal part of each head per axis of the (t, h, w, l) positions, as axes_dims_rope (32, 32, 32, 32).
        private const float RopeTheta = 10000f;
        private const int Axes = 4;

        /// <summary>Whether <paramref name="file"/> holds a FLUX.3 transformer.</summary>
        public static bool IsFlux3(GgufFile file) => file.Architecture == Flux2Gguf.Architecture && Prefix(file) != null;

        /// <summary>The prefix of the tensor names, or null when the file holds no FLUX.3 transformer.</summary>
        private static string Prefix(GgufFile file) {
            foreach (string prefix in new[] { "model.diffusion_model.", "" }) {
                if (file.ContainsTensor(prefix + "txt_mode_blocks.0.q_proj.weight")) {
                    return prefix;
                }
            }
            return null;
        }

        /// <summary>The config of the transformer in <paramref name="file"/>, from the shapes of its tensors.</summary>
        public static Flux3TransformerConfig Config(GgufFile file) {
            string p = Prefix(file);
            if (file.Architecture != Flux2Gguf.Architecture || p == null) {
                throw new ArgumentException($"{file.Path} holds no FLUX.3 transformer.");
            }
            return new Flux3TransformerConfig {
                InChannels = checked((int)file.GetTensor(p + "emb_in.image.weight").Columns),
                JointAttentionDim = checked((int)file.GetTensor(p + "txt_in.weight").Columns),
                FlowMap = file.ContainsTensor(p + "ref_time_in.in_layer.weight"),
            };
        }

        /// <summary>Builds the transformer of <paramref name="file"/>.</summary>
        public static ModelFile BuildTransformer(GgufFile file) {
            var config = Config(file);
            string p = Prefix(file);
            int inner = checked((int)file.GetTensor(p + "emb_in.image.weight").Rows);
            int headDim = checked((int)file.GetTensor(p + "txt_mode_blocks.0.norm.query_norm.scale").ElementCount);
            int heads = inner / headDim;
            int mlp = checked((int)file.GetTensor(p + "txt_mode_blocks.0.mlp_out.weight").Columns);
            int timeChannels = checked((int)file.GetTensor(p + "time_in.in_layer.weight").Columns);
            int modeBlocks = Count(file, p + "txt_mode_blocks.{0}.q_proj.weight");
            int singleBlocks = Count(file, p + "single_blocks.{0}.q_proj.weight");
            if (headDim % (2 * Axes) != 0) {
                throw new NotSupportedException($"{file.Path} has attention heads of {headDim} values, which is not a multiple of {2 * Axes}.");
            }

            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var img = graph.AddInput<float>(new DynamicTensorShape(1, -1, config.InChannels), "hidden_states");
            var txt = graph.AddInput<float>(new DynamicTensorShape(1, -1, config.JointAttentionDim), "encoder_hidden_states");
            var timestep = graph.AddInput<float>(new DynamicTensorShape(1), "timestep");
            var target = config.FlowMap ? graph.AddInput<float>(new DynamicTensorShape(1), "target_timestep") : null;
            var imgIds = graph.AddInput<float>(new DynamicTensorShape(1, -1, 4), "img_ids");
            var txtIds = graph.AddInput<float>(new DynamicTensorShape(1, -1, 4), "txt_ids");

            FunctionalTensor Weight(string name) => w.Weight(p + name);
            FunctionalTensor MatMul(FunctionalTensor x, string name) => w.MatMul(x, p + name);

            var ones = F.Constant(new Tensor<float>(new TensorShape(inner), Enumerable.Repeat(1f, inner).ToArray()));
            var zeros = F.Constant(new Tensor<float>(new TensorShape(inner), new float[inner]));
            FunctionalTensor Norm(FunctionalTensor x) => F.LayerNorm(x, ones, zeros, Eps);
            FunctionalTensor Modulate(FunctionalTensor x, FunctionalTensor shift, FunctionalTensor scale) => Norm(x) * (scale + 1f) + shift;

            // diffusers: timestep * 1000, Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0), TimestepEmbedding.
            // The image tokens are at the timestep, the text at 0. A flow map adds the embedding of the timestep that
            // the step jumps to, to both. Each is the same for all tokens of its stream: (1, 1, inner).
            int half = timeChannels / 2;
            var exponents = F.Constant(new Tensor<float>(new TensorShape(1, half),
                Enumerable.Range(0, half).Select(i => MathF.Exp(-MathF.Log(10000f) * i / half)).ToArray()));
            FunctionalTensor Embed(FunctionalTensor t, string name) {
                var angles = (t * 1000f).Unsqueeze(-1) * exponents;
                var x = F.Concat(new[] { F.Cos(angles), F.Sin(angles) }, -1);
                return MatMul(Silu(MatMul(x, name + ".in_layer.weight")), name + ".out_layer.weight").Unsqueeze(1);
            }
            var imageTemb = Embed(timestep, "time_in");
            var zeroTemb = Embed(F.ZerosLike(timestep, DataType.Float), "time_in");
            if (target != null) {
                var targetTemb = Embed(target, "ref_time_in");
                imageTemb += targetTemb;
                zeroTemb += targetTemb;
            }
            var imageAct = Silu(imageTemb);
            var zeroAct = Silu(zeroTemb);

            // Flux3Modulation: shift, scale, gate.
            FunctionalTensor[] Modulation(FunctionalTensor act, string name) {
                var mod = MatMul(act, name);
                return Enumerable.Range(0, 3).Select(i => mod[.., .., (i * inner)..((i + 1) * inner)]).ToArray();
            }
            var txtEarly = Modulation(zeroAct, "early_stream_modulations.txt.lin.weight");
            var txtSingle = Modulation(zeroAct, "single_stream_modulations.txt.lin.weight");
            var imgEarly = Modulation(imageAct, "early_stream_modulations.image.lin.weight");
            var imgSingle = Modulation(imageAct, "single_stream_modulations.image.lin.weight");

            txt = MatMul(txt, "txt_in.weight");
            img = MatMul(img, "emb_in.image.weight");

            var (imgCos, imgSin) = Rope(imgIds, headDim);
            var (txtCos, txtSin) = Rope(txtIds, headDim);
            FunctionalTensor ApplyRope(FunctionalTensor x, FunctionalTensor cos, FunctionalTensor sin) {
                // diffusers' apply_rotary_emb with interleaved pairs: (x0, x1) of each pair becomes (-x1, x0).
                var pair = x.Reshape(new[] { 1, heads, -1, headDim / 2, 2 });
                var turned = F.Concat(new[] { -pair[.., .., .., .., 1..], pair[.., .., .., .., ..1] }, -1).Reshape(new[] { 1, heads, -1, headDim });
                return x * cos + turned * sin;
            }
            // Query, key and value of (1, heads, tokens, headDim), with QK norm and rotary embedding.
            (FunctionalTensor q, FunctionalTensor k, FunctionalTensor v) Qkv(FunctionalTensor x, string block, FunctionalTensor cos, FunctionalTensor sin) {
                FunctionalTensor Heads(string name) => MatMul(x, block + name).Reshape(new[] { 1, -1, heads, headDim });
                var q = F.RMSNorm(Heads("q_proj.weight"), Weight(block + "norm.query_norm.scale"), Eps).Transpose(1, 2);
                var k = F.RMSNorm(Heads("k_proj.weight"), Weight(block + "norm.key_norm.scale"), Eps).Transpose(1, 2);
                return (ApplyRope(q, cos, sin), ApplyRope(k, cos, sin), Heads("v_proj.weight").Transpose(1, 2));
            }
            float attentionScale = 1f / MathF.Sqrt(headDim);
            FunctionalTensor Attend(FunctionalTensor q, FunctionalTensor keys, FunctionalTensor values, string block) =>
                MatMul(Doji.AI.Attention.ScaledDotProductAttention(q, keys, values, null, attentionScale)
                    .Transpose(1, 2).Reshape(new[] { 1, -1, inner }), block + "attn_out.weight");
            FunctionalTensor FeedForward(FunctionalTensor x, string block) {
                var h = MatMul(x, block + "mlp_in.weight");
                return MatMul(Silu(h[.., .., ..mlp]) * h[.., .., mlp..], block + "mlp_out.weight");
            }

            // Flux3ModeTransformerBlock: attention within the stream and the feedforward, both from the modulated input.
            FunctionalTensor ModeBlock(FunctionalTensor x, FunctionalTensor[] mod, string block, FunctionalTensor cos, FunctionalTensor sin) {
                var n = Modulate(x, mod[0], mod[1]);
                var (q, k, v) = Qkv(n, block, cos, sin);
                return x + mod[2] * (Attend(q, k, v, block) + FeedForward(n, block));
            }
            for (int b = 0; b < modeBlocks; b++) {
                txt = ModeBlock(txt, txtEarly, $"txt_mode_blocks.{b}.", txtCos, txtSin);
            }
            for (int b = 0; b < modeBlocks; b++) {
                img = ModeBlock(img, imgEarly, $"content_mode_blocks.image.{b}.", imgCos, imgSin);
            }

            // Flux3SingleTransformerBlock: the text and the image tokens attend to the keys of both, text first. Each
            // stream keeps its own tensor and modulation, so no layer needs the number of text tokens.
            for (int b = 0; b < singleBlocks; b++) {
                string block = $"single_blocks.{b}.";
                var nt = Modulate(txt, txtSingle[0], txtSingle[1]);
                var ni = Modulate(img, imgSingle[0], imgSingle[1]);
                var t = Qkv(nt, block, txtCos, txtSin);
                var i = Qkv(ni, block, imgCos, imgSin);
                var keys = F.Concat(new[] { t.k, i.k }, 2);
                var values = F.Concat(new[] { t.v, i.v }, 2);
                txt += txtSingle[2] * (Attend(t.q, keys, values, block) + FeedForward(nt, block));
                img += imgSingle[2] * (Attend(i.q, keys, values, block) + FeedForward(ni, block));
            }

            // BFL's final_layer.image.adaLN_modulation holds shift, then scale; diffusers' norm_out swaps them.
            var final = MatMul(imageAct, "final_layer.image.adaLN_modulation.1.weight");
            img = Modulate(img, final[.., .., ..inner], final[.., .., inner..]);
            graph.AddOutput(MatMul(img, "final_layer.image.linear.weight"), "out_sample");
            return w.Compile();
        }

        /// <summary>
        /// Builds the text encoder of FLUX.3 [klein] from the Qwen3-VL language model in <paramref name="file"/>: the
        /// hidden states of <paramref name="outLayers"/>, concatenated per token, as diffusers'
        /// <c>_get_qwen3_vl_prompt_embeds</c> stacks them. It takes the <c>position_ids</c> of the pipeline, which
        /// gives the padding position 1. No layer after the last of <paramref name="outLayers"/> runs.
        /// </summary>
        public static ModelFile BuildTextEncoder(GgufFile file, int[] outLayers) {
            var config = LlamaGguf.Config(file);
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var inputIds = graph.AddInput<int>(new DynamicTensorShape(1, -1), "input_ids");
            var attentionMask = graph.AddInput<int>(new DynamicTensorShape(1, -1), "attention_mask");
            var positionIds = graph.AddInput<int>(new DynamicTensorShape(1, -1), "position_ids");
            var hiddenStates = LlamaGguf.HiddenStates(w, config, inputIds, attentionMask, Enumerable.Max(outLayers), positionIds);
            graph.AddOutput(F.Concat(outLayers.Select(k => hiddenStates[k]).ToArray(), -1), "prompt_embeds");
            return w.Compile();
        }

        /// <summary>
        /// diffusers' Flux3PosEmbed: per axis of the (t, h, w, l) positions, the rotary embedding of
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
            var angles = (ids.Unsqueeze(-1) * perAxis).Reshape(new[] { 1, -1, headDim / 2 });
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
