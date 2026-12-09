using System;
using System.Linq;
using Doji.AI.Transformers;
using Doji.Gguf;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;
using static Doji.AI.Diffusers.GraphLayers;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Builds the drawing model of RD Flow 64, <c>PixelFlowModel</c> of rdflow (github.com/Retro-Diffusion/rd-flow-64),
    /// from its weights (<c>rd-flow-64.safetensors</c>): an hourglass transformer over the pixel grid. Window attention
    /// on the full and the half grid, global attention at a quarter of the grid over registers, text, palette and image
    /// tokens, then back up through the skips to the image head (OKLab and alpha) and the palette pointer head.
    /// </summary>
    /// <remarks>
    /// Inputs, with a dynamic batch B, text length L and palette length P:
    /// <list type="bullet">
    /// <item><c>sample</c> (B, n, n, 4) and <c>self_cond</c> (B, n, n, 4): the noisy image and the last guess, in the
    /// model space of rdflow (zeros for no guess).</item>
    /// <item><c>timestep</c> (B): t from 0 (noise) to 1 (clean).</item>
    /// <item><c>text</c> (B, L, text_dim) and <c>text_mask</c> (B, L), 1 for a token. A row whose mask is all 0 is
    /// unconditional.</item>
    /// <item><c>bg</c> (B) int: 0 unknown, 1 opaque, 2 transparent.</item>
    /// <item><c>palette_features</c> (B, P, 3 + 6 colour_freqs): the OKLab of each palette colour and its Fourier
    /// features (<see cref="RDFlowPalette.Features"/>), <c>palette_ramp</c> (B, P) int, <c>palette_level</c> (B, P)
    /// and <c>palette_valid</c> (B, P), 1 for a colour. For a sample without a palette every slot is invalid. rdflow
    /// leaves the palette tokens out then, which gives the same result: no other token sees them.</item>
    /// </list>
    /// Outputs: <c>x0</c> (B, n, n, 4), the predicted clean image, and <c>logits</c> (B, n n, 1 + P), the pointer
    /// logits: 0 transparent, 1 + s palette slot s, not masked for invalid slots.
    /// Style 0, source 6 and the unknown attributes, with which rdflow samples, are constants of the graph.
    /// </remarks>
    internal static class RDFlowGraph {

        private const float Eps = 1e-6f;
        private const int Channels = 4;
        /// <summary>The source tag that rdflow samples with (its cleanest training source).</summary>
        private const int Source = 6;
        private const int AttributeCount = 4;
        private const float MaskedOut = -1e9f;

        public static ModelFile Build(IWeights w, FunctionalGraph graph, RDFlowArchitecture cfg) {
            if (cfg.CoreLevel != 2 || !cfg.PaletteTokens || !cfg.SelfCond) {
                throw new NotSupportedException("Only RD Flow models with a core at level 2, palette tokens and self-conditioning are supported.");
            }
            int n0 = cfg.Size, n1 = n0 / 2, nc = n0 / 4;
            int colourFeatures = 3 + 6 * cfg.ColourFreqs;

            var sample = graph.AddInput<float>(new DynamicTensorShape(-1, n0, n0, Channels), "sample");
            var selfCond = graph.AddInput<float>(new DynamicTensorShape(-1, n0, n0, Channels), "self_cond");
            var timestep = graph.AddInput<float>(new DynamicTensorShape(-1), "timestep");
            var text = graph.AddInput<float>(new DynamicTensorShape(-1, -1, cfg.TextDim), "text");
            var textMask = graph.AddInput<float>(new DynamicTensorShape(-1, -1), "text_mask");
            var bg = graph.AddInput<int>(new DynamicTensorShape(-1), "bg");
            var palFeatures = graph.AddInput<float>(new DynamicTensorShape(-1, -1, colourFeatures), "palette_features");
            var palRamp = graph.AddInput<int>(new DynamicTensorShape(-1, -1), "palette_ramp");
            var palLevel = graph.AddInput<float>(new DynamicTensorShape(-1, -1), "palette_level");
            var palValid = graph.AddInput<float>(new DynamicTensorShape(-1, -1), "palette_valid");

            FunctionalTensor Lin(FunctionalTensor x, string name) => Linear(w, x, name);
            FunctionalTensor Row(string table, int index) => w.Embedding(table, F.Constant(new[] { index }));

            // The conditioning vector c (B, dc). An unconditional row has zeros for text, and reads only the learned
            // null text, which every row has in front of its text.
            var hasText = F.ReduceMax(textMask, 1, true);                                          // (B, 1)
            var dropped = 1f - hasText;
            text *= hasText.Unsqueeze(-1);
            var nullText = text[.., ..1, ..] * 0f + w.Weight("null_text").Unsqueeze(0);            // (B, 1, D)
            text = F.Concat(new[] { nullText, text }, 1);
            var tmask = F.Concat(new[] { dropped, textMask }, 1);                                  // (B, 1 + L)
            var pooled = F.ReduceSum(text * tmask.Unsqueeze(-1), 1) / F.Max(F.ReduceSum(tmask, 1, true), F.Constant(1f));
            var c = Lin(Silu(Lin(TimestepEmbedding(timestep * 1000f, 256, false, 0f), "t_mlp.0")), "t_mlp.2")
                + Row("style.weight", 0) + Row("source.weight", Source) + Lin(pooled, "text_pool");
            if (cfg.Attrs) {
                for (int j = 0; j < AttributeCount; j++) {
                    c += Row($"attr_emb.{j}.weight", 0);
                }
            }
            if (cfg.BgMode) {
                c += w.Embedding("bg_emb.weight", bg);
            }
            var cAct = Silu(c);

            // The hourglass down.
            var xin = F.Concat(new[] { sample.Reshape(new[] { 0, n0 * n0, Channels }), selfCond.Reshape(new[] { 0, n0 * n0, Channels }) }, -1);
            var h0 = WindowLevel(w, cfg, Lin(xin, "inp"), cAct, "down0", n0, cfg.Depth0, cfg.D0);
            var h1 = WindowLevel(w, cfg, Lin(Merge(h0, n0, cfg.D0), "merge0"), cAct, "down1", n1, cfg.Depth1, cfg.D1);

            // The text adapter: blocks with their tables as the only modulation, and no positions.
            var ctx = Lin(text, "text_proj");
            var textAttentionMask = Additive(tmask);
            for (int i = 0; i < cfg.TextAdapter; i++) {
                ctx = Block(w, ctx, null, $"adapter.{i}", (x, name) => Attention(w, cfg, x, name, textAttentionMask, null, null, 0), null);
            }

            // The core: registers, text, palette and image tokens; the image tokens with 2-D rotary positions.
            var hc = Lin(Merge(h1, n1, cfg.D1), "merge1");
            var modality = w.Weight("modality");
            FunctionalTensor Modality(int i) => modality[i..(i + 1), ..];
            var registers = ctx[.., ..1, ..] * 0f + (w.Weight("registers") + Modality(0)).Unsqueeze(0);
            var palEmbed = PaletteEmbed(w, palFeatures, palRamp, palLevel);
            var tokens = F.Concat(new[] {
                registers,
                ctx + Modality(1),
                Lin(palEmbed, "pal_tok") + Modality(3),
                hc + Modality(2),
            }, 1);
            var registerMask = hasText * 0f + F.Constant(new TensorShape(cfg.NRegisters), Enumerable.Repeat(1f, cfg.NRegisters).ToArray());
            var imageMask = hc[.., .., ..1].Reshape(new[] { 0, -1 }) * 0f + 1f;
            var keyMask = Additive(F.Concat(new[] { registerMask, tmask, palValid, imageMask }, 1));
            var (cos, sin) = RopeTables(GridXY(nc), cfg.HeadDim, cfg.RopeTheta, new[] { nc * nc, cfg.HeadDim / 2 });
            var coreMod = Lin(cAct, "core_ada").Reshape(new[] { 0, 6, cfg.Dc });
            for (int i = 0; i < cfg.DepthCore; i++) {
                tokens = Block(w, tokens, coreMod, $"core.{i}", (x, name) => Attention(w, cfg, x, name, keyMask, cos, sin, nc * nc), null);
            }
            hc = tokens[.., (^(nc * nc)).., ..];

            // The hourglass up, with the skips.
            var u1 = WindowLevel(w, cfg, Lin(F.Concat(new[] { Split(Lin(hc, "split1"), n1, cfg.D1), h1 }, -1), "skip1"), cAct, "up1", n1, cfg.Depth1, cfg.D1);
            var u0 = WindowLevel(w, cfg, Lin(F.Concat(new[] { Split(Lin(u1, "split0"), n0, cfg.D0), h0 }, -1), "skip0"), cAct, "up0", n0, cfg.Depth0, cfg.D0);
            u0 = F.RMSNorm(u0, w.Weight("out_norm.w"), Eps);
            graph.AddOutput(Lin(u0, "x_head").Reshape(new[] { 0, n0, n0, Channels }), "x0");

            // The pointer head: each pixel against each palette colour, and against transparent.
            var keys = Lin(Silu(Lin(palEmbed, "k.0")), "k.2");
            var scores = F.MatMul(Lin(u0, "q"), keys.Transpose(1, 2)) * (1f / MathF.Sqrt(cfg.Dk));
            graph.AddOutput(F.Concat(new[] { Lin(u0, "transparent"), scores }, -1), "logits");
            return w.Compile();
        }

        /// <summary>
        /// Builds rdflow's prompt reader from the Qwen3-VL language model in <paramref name="file"/>: the first
        /// <paramref name="layers"/> decoder layers, the final norm of the model, then an RMS norm without weight per
        /// token (torch's default epsilon). Inputs <c>input_ids</c> and <c>attention_mask</c> (1, tokens); output
        /// <c>text_features</c> (1, tokens, hidden). No later layer runs.
        /// </summary>
        public static ModelFile BuildTextEncoder(GgufFile file, int layers) {
            var config = LlamaGguf.Config(file);
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var inputIds = graph.AddInput<int>(new DynamicTensorShape(1, -1), "input_ids");
            var attentionMask = graph.AddInput<int>(new DynamicTensorShape(1, -1), "attention_mask");
            var h = LlamaGguf.HiddenStates(w, config, inputIds, attentionMask, layers)[layers];
            if (layers < config.NumHiddenLayers) {
                float eps = file.GetValue<float>($"{file.Architecture}.attention.layer_norm_rms_epsilon");
                h = F.RMSNorm(h, w.Weight("output_norm.weight"), eps);
            }
            var ones = F.Constant(new TensorShape(config.HiddenSize), Enumerable.Repeat(1f, config.HiddenSize).ToArray());
            graph.AddOutput(F.RMSNorm(h, ones, TorchFloatEps), "text_features");
            return w.Compile();
        }

        /// <summary>torch.finfo(torch.float32).eps, the epsilon of torch's rms_norm when it is not given.</summary>
        private const float TorchFloatEps = 1.1920929e-07f;

        /// <summary>A palette colour: its OKLab (Fourier) embedding, its ramp and where on the ramp. (B, P, colour_hidden).</summary>
        private static FunctionalTensor PaletteEmbed(IWeights w, FunctionalTensor features, FunctionalTensor ramp, FunctionalTensor level) {
            var e = Linear(w, Silu(Linear(w, features, "colour.mlp.0")), "colour.mlp.2");
            var rampEmbed = w.Embedding("ramp_emb.weight", ramp.Reshape(new[] { -1 })).ReshapeLike(e);
            return e + rampEmbed + Linear(w, level.Unsqueeze(-1), "level_proj");
        }

        /// <summary>0 where <paramref name="mask"/> is 1 and a large negative value where it is 0, as (B, 1, 1, keys).</summary>
        private static FunctionalTensor Additive(FunctionalTensor mask) => ((1f - mask) * MaskedOut).Unsqueeze(1).Unsqueeze(1);

        /// <summary>
        /// rdflow's Block: pre-norm attention and SwiGLU, with adaLN-single modulation: the shared
        /// <paramref name="mod"/> (B, 6, d) of the level plus the block's own table, or the table alone for null.
        /// </summary>
        private static FunctionalTensor Block(IWeights w, FunctionalTensor x, FunctionalTensor mod, string name,
            Func<FunctionalTensor, string, FunctionalTensor> attention, int? grid) {
            var table = w.Weight(name + ".table").Unsqueeze(0);
            var m = mod == null ? table : mod + table;
            FunctionalTensor Part(int i) => m[.., i..(i + 1), ..];
            var h = F.RMSNorm(x, w.Weight(name + ".n1.w"), Eps) * (Part(1) + 1f) + Part(0);
            x += Part(2) * attention(h, name + ".attn");
            h = F.RMSNorm(x, w.Weight(name + ".n2.w"), Eps) * (Part(4) + 1f) + Part(3);
            return x + Part(5) * SwiGLU(w, h, name + ".mlp", grid);
        }

        /// <summary>
        /// rdflow's Attention on (B, tokens, d): qkv, RMS norms of the query and key heads, the 2-D rotary embedding
        /// of the last <paramref name="rotated"/> tokens (none without <paramref name="cos"/>), the output projection.
        /// </summary>
        private static FunctionalTensor Attention(IWeights w, RDFlowArchitecture cfg, FunctionalTensor x, string name, FunctionalTensor mask,
            FunctionalTensor cos, FunctionalTensor sin, int rotated) {
            var (q, k, v, d) = Qkv(w, cfg, x, name);
            if (cos != null) {
                q = F.Concat(new[] { q[.., .., ..^rotated, ..], Rotate(q[.., .., ^rotated.., ..], cos, sin, cfg.HeadDim) }, 2);
                k = F.Concat(new[] { k[.., .., ..^rotated, ..], Rotate(k[.., .., ^rotated.., ..], cos, sin, cfg.HeadDim) }, 2);
            }
            var o = Doji.AI.Attention.ScaledDotProductAttention(q, k, v, mask, 1f / MathF.Sqrt(cfg.HeadDim), mergeHeads: true);
            return Linear(w, o, name + ".out");
        }

        /// <summary>The query, key and value heads (B, heads, tokens, head_dim), the query and key RMS-normed.</summary>
        private static (FunctionalTensor, FunctionalTensor, FunctionalTensor, int) Qkv(IWeights w, RDFlowArchitecture cfg, FunctionalTensor x, string name) {
            int d = w.Shape(name + ".out.weight")[0];
            int hd = cfg.HeadDim, heads = d / hd;
            var qkv = Linear(w, x, name + ".qkv");
            FunctionalTensor Heads(int i) => qkv[.., .., (i * d)..((i + 1) * d)].Reshape(new[] { 0, -1, heads, hd }).Transpose(1, 2);
            var q = F.RMSNorm(Heads(0), w.Weight(name + ".qn.w"), Eps);
            var k = F.RMSNorm(Heads(1), w.Weight(name + ".kn.w"), Eps);
            return (q, k, Heads(2), d);
        }

        /// <summary>rdflow's apply_rope: the first and the second half of each head turn by the angles of the tables.</summary>
        private static FunctionalTensor Rotate(FunctionalTensor x, FunctionalTensor cos, FunctionalTensor sin, int headDim) {
            int half = headDim / 2;
            int rank = 4;
            var x1 = Last(x, 0, half, rank);
            var x2 = Last(x, half, headDim, rank);
            return F.Concat(new[] { x1 * cos - x2 * sin, x1 * sin + x2 * cos }, -1);
        }

        /// <summary>The values <paramref name="start"/> to <paramref name="end"/> of the last axis of a tensor of rank 4 or 5.</summary>
        private static FunctionalTensor Last(FunctionalTensor x, int start, int end, int rank) => rank == 5
            ? x[.., .., .., .., start..end]
            : x[.., .., .., start..end];

        /// <summary>
        /// rdflow's SwiGLU: <c>w2(silu(g) a)</c> with (a, g) the halves of <c>w1(x)</c>, and on a grid of
        /// <paramref name="grid"/> x <paramref name="grid"/> tokens a 3 x 3 depthwise convolution of a.
        /// </summary>
        private static FunctionalTensor SwiGLU(IWeights w, FunctionalTensor x, string name, int? grid) {
            int hidden = w.Shape(name + ".w2.weight")[1];
            var ag = Linear(w, x, name + ".w1");
            var a = ag[.., .., ..hidden];
            var g = ag[.., .., hidden..];
            if (grid is int n) {
                var image = a.Transpose(1, 2).Reshape(new[] { 0, hidden, n, n });
                image = F.Conv2D(image, w.Weight(name + ".conv.weight"), w.Weight(name + ".conv.bias"), 1, 1, 1, hidden);
                a = image.Reshape(new[] { 0, hidden, n * n }).Transpose(1, 2);
            }
            return Linear(w, Silu(g) * a, name + ".w2");
        }

        /// <summary>
        /// rdflow's WindowLevel: blocks of window attention on an n x n grid (B, n n, d), the windows of odd blocks
        /// shifted by half a window, with the rotary positions of the pixels in the grid.
        /// </summary>
        private static FunctionalTensor WindowLevel(IWeights w, RDFlowArchitecture cfg, FunctionalTensor x, FunctionalTensor cAct, string name, int n, int depth, int d) {
            int win = cfg.Window;
            int count = (n / win) * (n / win);
            var mod = Linear(w, cAct, name + ".ada").Reshape(new[] { 0, 6, d });
            for (int i = 0; i < depth; i++) {
                int shift = i % 2 == 1 ? win / 2 : 0;
                var (cos, sin) = RopeTables(WindowXY(n, win, shift), cfg.HeadDim, cfg.RopeTheta, new[] { count, 1, win * win, cfg.HeadDim / 2 });
                x = Block(w, x, mod, $"{name}.blocks.{i}", (h, attn) => {
                    var windows = Windows(h, n, win, shift, d);
                    return Unwindows(WindowAttention(w, cfg, windows, attn, cos, sin, count), n, win, shift, d);
                }, n);
            }
            return x;
        }

        /// <summary>Attention within each window of (B windows, w w, d), with rotary tables (windows, 1, w w, head_dim / 2).</summary>
        private static FunctionalTensor WindowAttention(IWeights w, RDFlowArchitecture cfg, FunctionalTensor x, string name,
            FunctionalTensor cos, FunctionalTensor sin, int count) {
            var (q, k, v, d) = Qkv(w, cfg, x, name);
            int hd = cfg.HeadDim, heads = d / hd, tokens = cfg.Window * cfg.Window;
            // (B windows, heads, tokens, hd) as (B, windows, heads, tokens, hd), so the tables broadcast per window.
            FunctionalTensor Turn(FunctionalTensor t) {
                var g = t.Reshape(new[] { -1, count, heads, tokens, hd });
                var x1 = Last(g, 0, hd / 2, 5);
                var x2 = Last(g, hd / 2, hd, 5);
                return F.Concat(new[] { x1 * cos - x2 * sin, x1 * sin + x2 * cos }, -1).Reshape(new[] { -1, heads, tokens, hd });
            }
            var o = Doji.AI.Attention.ScaledDotProductAttention(Turn(q), Turn(k), v, null, 1f / MathF.Sqrt(hd), mergeHeads: true);
            return Linear(w, o, name + ".out");
        }

        /// <summary>(B, n n, d) to the windows (B (n/w)², w w, d) of the grid rolled by -<paramref name="shift"/>.</summary>
        private static FunctionalTensor Windows(FunctionalTensor x, int n, int win, int shift, int d) {
            var g = Roll(x.Reshape(new[] { 0, n, n, d }), -shift, n);
            g = g.Reshape(new[] { 0, n / win, win, n / win, win, d }).Permute(new[] { 0, 1, 3, 2, 4, 5 });
            return g.Reshape(new[] { -1, win * win, d });
        }

        /// <summary>The inverse of <see cref="Windows"/>.</summary>
        private static FunctionalTensor Unwindows(FunctionalTensor x, int n, int win, int shift, int d) {
            var g = x.Reshape(new[] { -1, n / win, n / win, win, win, d }).Permute(new[] { 0, 1, 3, 2, 4, 5 }).Reshape(new[] { -1, n, n, d });
            return Roll(g, shift, n).Reshape(new[] { -1, n * n, d });
        }

        /// <summary>torch.roll of the grid axes 1 and 2 of (B, n, n, d) by <paramref name="shift"/>.</summary>
        private static FunctionalTensor Roll(FunctionalTensor g, int shift, int n) {
            int s = ((-shift) % n + n) % n; // new[i] = old[i + s]
            if (s == 0) {
                return g;
            }
            g = F.Concat(new[] { g[.., s.., .., ..], g[.., ..s, .., ..] }, 1);
            return F.Concat(new[] { g[.., .., s.., ..], g[.., .., ..s, ..] }, 2);
        }

        /// <summary>rdflow's merge: (B, n n, D) to (B, (n/2)², 4 D), 2 x 2 patches.</summary>
        private static FunctionalTensor Merge(FunctionalTensor x, int n, int d) =>
            x.Reshape(new[] { 0, n / 2, 2, n / 2, 2, d }).Permute(new[] { 0, 1, 3, 2, 4, 5 }).Reshape(new[] { 0, (n / 2) * (n / 2), 4 * d });

        /// <summary>rdflow's split: (B, (n/2)², 4 D) to (B, n n, D).</summary>
        private static FunctionalTensor Split(FunctionalTensor x, int n, int d) =>
            x.Reshape(new[] { 0, n / 2, n / 2, 2, 2, d }).Permute(new[] { 0, 1, 3, 2, 4, 5 }).Reshape(new[] { 0, n * n, d });

        /// <summary>rdflow's grid_xy: the (x, y) of each pixel of an n x n grid, row-major.</summary>
        private static float[,] GridXY(int n) {
            var xy = new float[n * n, 2];
            for (int r = 0; r < n; r++) {
                for (int c = 0; c < n; c++) {
                    xy[r * n + c, 0] = c;
                    xy[r * n + c, 1] = r;
                }
            }
            return xy;
        }

        /// <summary>
        /// The positions of rdflow's <c>WindowLevel._windows(grid_xy, shift)</c>: the pixels of the grid rolled by
        /// -shift, window by window, row-major within each window.
        /// </summary>
        private static float[,] WindowXY(int n, int win, int shift) {
            int per = n / win;
            var xy = new float[n * n, 2];
            int i = 0;
            for (int wy = 0; wy < per; wy++) {
                for (int wx = 0; wx < per; wx++) {
                    for (int iy = 0; iy < win; iy++) {
                        for (int ix = 0; ix < win; ix++, i++) {
                            xy[i, 0] = (wx * win + ix + shift) % n;
                            xy[i, 1] = (wy * win + iy + shift) % n;
                        }
                    }
                }
            }
            return xy;
        }

        /// <summary>rdflow's rope_tables: per position, the angles x f and y f for head_dim / 4 frequencies each.</summary>
        private static (FunctionalTensor, FunctionalTensor) RopeTables(float[,] xy, int headDim, float theta, int[] shape) {
            int quarter = headDim / 4, count = xy.GetLength(0), half = headDim / 2;
            var cos = new float[count * half];
            var sin = new float[cos.Length];
            for (int p = 0; p < count; p++) {
                for (int a = 0; a < 2; a++) {
                    for (int f = 0; f < quarter; f++) {
                        float angle = xy[p, a] * MathF.Pow(theta, -(float)f / quarter);
                        int i = p * half + a * quarter + f;
                        cos[i] = MathF.Cos(angle);
                        sin[i] = MathF.Sin(angle);
                    }
                }
            }
            var s = new TensorShape(shape);
            return (F.Constant(new Tensor<float>(s, cos)), F.Constant(new Tensor<float>(s, sin)));
        }
    }
}
