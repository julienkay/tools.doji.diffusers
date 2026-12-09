using Doji.AI.ModelHub;
using Doji.AI.Transformers;
using Doji.Downloads;
using Doji.Gguf;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// RD Flow 64 by Retro Diffusion (https://retrodiffusion.ai): 64 x 64 pixel art from a caption. A port of the
    /// <c>Pipeline</c> of rdflow (github.com/Retro-Diffusion/rd-flow-64), which is not a diffusers pipeline.
    /// </summary>
    /// <remarks>
    /// The drawing model works on the pixel grid in OKLab and alpha, with flow matching. Once the image is mostly formed,
    /// a palette is fixed (the given one, or one extracted from the model's own guess), and a pointer head picks a
    /// palette colour or transparent for every pixel. The prompt reader is the first layers of Qwen3-VL-4B-Instruct,
    /// here from a GGUF file of llama.cpp.
    /// </remarks>
    public class RDFlowPipeline : IDisposable {

        public const string DefaultModel = "Retro-Diffusion/rd-flow-64";
        public const string DefaultWeights = "rd-flow-64.safetensors";
        public const string DefaultTextEncoderModel = "AtomicChat/FLUX-3-Image-Klein-GGUF";
        public const string DefaultTextEncoderFile = "text_encoders/Qwen3-VL-4B-Instruct-Q8_0.gguf";

        // flow.py's sample defaults
        private const float PaletteAt = 0.6f;
        private const float PointerFrom = 0.35f;
        private const float CommitFrom = 0.55f;
        private const float CommitThreshold = 0.9f;
        private const int Channels = 4;

        public RDFlowModel Model { get; }
        public TextEncoder TextEncoder { get; }
        public PreTrainedTokenizerBase Tokenizer { get; }
        public RDFlowConfig Config => Model.Config;

        private readonly BackendType _backend;

        public RDFlowPipeline(RDFlowModel model, TextEncoder textEncoder, PreTrainedTokenizerBase tokenizer, BackendType backend = BackendType.GPUCompute) {
            Model = model ?? throw new ArgumentNullException(nameof(model));
            TextEncoder = textEncoder ?? throw new ArgumentNullException(nameof(textEncoder));
            Tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
            _backend = backend;
        }

        /// <summary>
        /// Loads RD Flow 64 through AI Model Hub: the drawing model from <paramref name="modelId"/>
        /// (<c>config.json</c> and <paramref name="weights"/>), and the prompt reader and its tokenizer from the GGUF
        /// file of Qwen3-VL-4B-Instruct <paramref name="textEncoderFile"/> in <paramref name="textEncoderModelId"/>.
        /// Without waiting: works in the Editor and for bundled or already downloaded models on Windows, macOS, Linux,
        /// and iOS.
        /// </summary>
        public static RDFlowPipeline FromPretrained(string modelId = DefaultModel, string weights = DefaultWeights,
            string textEncoderModelId = DefaultTextEncoderModel, string textEncoderFile = DefaultTextEncoderFile,
            BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadAsync(modelId, weights, textEncoderModelId, textEncoderFile, null, true, backend, null, default));
        }

        /// <inheritdoc cref="FromPretrained"/>
        /// <remarks>Works on every platform except the Web.</remarks>
        public static Task<RDFlowPipeline> FromPretrainedAsync(string modelId = DefaultModel, string weights = DefaultWeights,
            string textEncoderModelId = DefaultTextEncoderModel, string textEncoderFile = DefaultTextEncoderFile,
            BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsync(modelId, weights, textEncoderModelId, textEncoderFile, null, false, backend, progress, cancellationToken);
        }

        /// <summary>
        /// Loads the pipeline with <paramref name="tokenizer"/> instead of the tokenizer of the GGUF file, for a GGUF
        /// file without one.
        /// </summary>
        internal static Task<RDFlowPipeline> LoadAsync(string modelId, string weights, string textEncoderModelId, string textEncoderFile,
            PreTrainedTokenizerBase tokenizer, bool sync, BackendType backend, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            return LoadAsyncImpl(modelId, weights, textEncoderModelId, textEncoderFile, tokenizer, sync, backend, progress, cancellationToken);
        }

        private static async Task<RDFlowPipeline> LoadAsyncImpl(string modelId, string weights, string textEncoderModelId, string textEncoderFile,
            PreTrainedTokenizerBase tokenizer, bool sync, BackendType backend, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            var repos = await DiffusionPipeline.OpenAllAsync(sync, progress, cancellationToken,
                HubRequest.Files(modelId, "config.json", weights), HubRequest.Files(textEncoderModelId, textEncoderFile));
            var config = await repos[0].ReadJsonAsync<RDFlowConfig>("config.json");
            string weightsPath = await repos[0].GetFilePathAsync(weights);
            string textEncoderPath = await repos[1].GetFilePathAsync(textEncoderFile);
            return await DiffusionPipeline.DisposeOnFailure(track => {
                var gguf = GgufFile.Open(textEncoderPath);
                var tok = tokenizer ?? GgufTokenizer.Load(gguf);
                var model = RDFlowModel.FromSafetensors(weightsPath, config, backend); track(model);
                var textEncoder = new TextEncoder(RDFlowGraph.BuildTextEncoder(gguf, config.TextEncoder.Layers), null, backend); track(textEncoder);
                return Task.FromResult(new RDFlowPipeline(model, textEncoder, tok, backend));
            });
        }

        public RDFlowOutput Generate(RDFlowParameters parameters) {
            return SyncTask.Run(GenerateAsync(parameters, sync: true));
        }

        /// <summary>Generates over several frames, so that the app keeps rendering.</summary>
        public Task<RDFlowOutput> GenerateAsync(RDFlowParameters parameters) {
            return GenerateAsync(parameters, sync: false);
        }

        /// <summary>The token ids of a caption, as rdflow reads it: no chat template, no special tokens.</summary>
        internal int[] Tokenize(string caption) {
            return Tokenizer.Encode(caption, addSpecialTokens: false, truncation: Truncation.LongestFirst,
                maxLength: Config.TextEncoder.MaxTokens).InputIds.ToArray();
        }

        /// <summary>The text features of a caption, (tokens, text_dim) as a flat array.</summary>
        internal async Task<float[]> EncodeAsync(string caption, bool sync) {
            int[] ids = Tokenize(caption);
            var shape = new TensorShape(1, ids.Length);
            using var inputIds = new Tensor<int>(shape, ids);
            using var mask = new Tensor<int>(shape, Enumerable.Repeat(1, ids.Length).ToArray());
            var output = await TextEncoder.ExecuteAsync(inputIds, mask, sync);
            return (output[0] as Tensor<float>).DownloadToArray();
        }

        private async Task<RDFlowOutput> GenerateAsync(RDFlowParameters p, bool sync) {
            if (string.IsNullOrEmpty(p.Prompt)) {
                throw new ArgumentException("RD Flow needs a caption.", nameof(p.Prompt));
            }
            var arch = Config.Architecture;
            var sampler = Config.Sampler;
            int n = arch.Size, pixels = n * n, size = pixels * Channels;
            int count = p.NumImages;
            int steps = p.NumInferenceSteps ?? sampler.Steps;
            float guidance = p.GuidanceScale ?? sampler.Guidance;
            int seed = p.Seed ?? new System.Random().Next();

            float[] text = await EncodeAsync(p.Prompt, sync);
            int length = text.Length / arch.TextDim;

            // The noise of image i comes from seed + i, so an image never depends on the batch.
            float[] x = p.Noise ?? Enumerable.Range(0, count).SelectMany(i => Noise(seed + i, size)).ToArray();
            if (x.Length != count * size) {
                throw new ArgumentException($"The noise needs {count} x {n} x {n} x {Channels} values.", nameof(p.Noise));
            }
            x = (float[])x.Clone();

            Color32[][] palette = null;
            if (p.Palette is { Length: > 0 }) {
                var locked = RDFlowPalette.RampOrder(p.Palette.Select(c => new Color32(c.r, c.g, c.b, 255)).Distinct()).Take(RDFlowPalette.MaxColours).ToArray();
                palette = Enumerable.Repeat(locked, count).ToArray();
            }
            PaletteInputs pal = palette != null ? new PaletteInputs(palette, arch.ColourFreqs) : null;

            // flow.py: t from 0 (noise) to 1 (clean), more steps at high noise.
            var ts = Enumerable.Range(0, steps + 1).Select(i => {
                float t = (float)i / steps;
                return t / (t + sampler.Shift * (1 - t));
            }).ToArray();

            float[] xHat = null, selfCond = null, probs = null;
            float[] logits = null;
            int logitWidth = 0;
            for (int i = 0; i < steps; i++) {
                float t = ts[i], t2 = ts[i + 1];
                if (pal == null && t >= PaletteAt && xHat != null) {
                    palette = Enumerable.Range(0, count).Select(b => RDFlowPalette.Extract(xHat, b * size, pixels)).ToArray();
                    pal = new PaletteInputs(palette, arch.ColourFreqs);
                }
                bool guide = guidance != 1f && sampler.GuidanceInterval[0] <= t && t <= sampler.GuidanceInterval[1];
                int rows = guide ? 2 * count : count;
                (float[] x0, float[] lg) = await RunAsync(x, selfCond, t, text, length, p.Transparent, pal, count, sync);
                if (guide) {
                    var (xu, lgu) = await RunAsync(x, selfCond, t, null, length, p.Transparent, pal, count, sync);
                    (x0, lg) = (x0.Concat(xu).ToArray(), lg.Concat(lgu).ToArray());
                }
                logits = lg;
                logitWidth = lg.Length / (rows * pixels);
                xHat = Guide(x0, count * size, guide ? guidance : (float?)null);
                if (pal != null && t >= PointerFrom) {
                    var (pc, xp) = Expected(lg, 0, pal, count, pixels, logitWidth);
                    probs = pc;
                    if (guide) {
                        var (_, xpu) = Expected(lg, count * pixels * logitWidth, pal, count, pixels, logitWidth);
                        for (int j = 0; j < xp.Length; j++) {
                            xp[j] = xpu[j] + guidance * (xp[j] - xpu[j]);
                        }
                    }
                    if (t >= CommitFrom) {
                        Commit(xp, probs, pal, count, pixels);
                    }
                    xHat = xp;
                }
                selfCond = xHat;
                float scale = (t2 - t) / MathF.Max(1 - t, 1e-4f);
                for (int j = 0; j < x.Length; j++) {
                    x[j] += scale * (xHat[j] - x[j]);
                }
                p.Callback?.Invoke(i, t, x);
            }
            if (pal == null) {
                // Too few steps to reach the palette: rdflow takes it from the last guess, and the pointer head of the
                // last run reads it. Here the model runs once more with it.
                palette = Enumerable.Range(0, count).Select(b => RDFlowPalette.Extract(xHat, b * size, pixels)).ToArray();
                pal = new PaletteInputs(palette, arch.ColourFreqs);
                (_, logits) = await RunAsync(x, selfCond, ts[steps - 1], text, length, p.Transparent, pal, count, sync);
                logitWidth = logits.Length / (count * pixels);
                probs = null;
            }
            if (probs == null) {
                (probs, _) = Expected(logits, 0, pal, count, pixels, logitWidth);
            }

            var images = new RDFlowImage[count];
            int slots = pal.Slots + 1;
            for (int b = 0; b < count; b++) {
                var tokens = new int[pixels];
                var rgba = new Color32[pixels];
                for (int q = 0; q < pixels; q++) {
                    int best = 0;
                    int row = (b * pixels + q) * slots;
                    for (int s = 1; s < slots; s++) {
                        if (probs[row + s] > probs[row + best]) {
                            best = s;
                        }
                    }
                    tokens[q] = best;
                    rgba[q] = best == 0 ? new Color32(0, 0, 0, 0) : palette[b][best - 1];
                }
                images[b] = new RDFlowImage(n, rgba, tokens, palette[b], seed + b);
            }
            return new RDFlowOutput(images);
        }

        /// <summary>The conditional rows guided by the unconditional ones that follow them, or the rows as they are.</summary>
        private static float[] Guide(float[] output, int length, float? guidance) {
            var result = new float[length];
            for (int j = 0; j < length; j++) {
                result[j] = guidance is float g ? output[length + j] + g * (output[j] - output[length + j]) : output[j];
            }
            return result;
        }

        /// <summary>
        /// The pointer probabilities of each pixel (invalid slots masked; only transparent for an image without
        /// colours) and their expected value in the model space: flow.py's <c>expected</c>.
        /// </summary>
        private static (float[] probs, float[] x) Expected(float[] logits, int offset, PaletteInputs pal, int count, int pixels, int width) {
            int slots = pal.Slots + 1;
            var probs = new float[count * pixels * slots];
            var x = new float[count * pixels * Channels];
            for (int b = 0; b < count; b++) {
                int colours = pal.Counts[b];
                for (int q = 0; q < pixels; q++) {
                    int src = offset + (b * pixels + q) * width;
                    int dst = (b * pixels + q) * slots;
                    float max = float.NegativeInfinity;
                    for (int s = 0; s <= colours; s++) {
                        max = MathF.Max(max, logits[src + s]);
                    }
                    float sum = 0;
                    for (int s = 0; s <= colours; s++) {
                        float e = MathF.Exp(logits[src + s] - max);
                        probs[dst + s] = e;
                        sum += e;
                    }
                    for (int s = 0; s <= colours; s++) {
                        probs[dst + s] /= sum;
                        for (int c = 0; c < Channels; c++) {
                            x[(b * pixels + q) * Channels + c] += probs[dst + s] * pal.ModelSpace[(b * slots + s) * Channels + c];
                        }
                    }
                }
            }
            return (probs, x);
        }

        /// <summary>Pixels whose most likely slot is at least <see cref="CommitThreshold"/> take its exact value.</summary>
        private static void Commit(float[] x, float[] probs, PaletteInputs pal, int count, int pixels) {
            int slots = pal.Slots + 1;
            for (int b = 0; b < count; b++) {
                for (int q = 0; q < pixels; q++) {
                    int row = (b * pixels + q) * slots;
                    int best = 0;
                    for (int s = 1; s < slots; s++) {
                        if (probs[row + s] > probs[row + best]) {
                            best = s;
                        }
                    }
                    if (probs[row + best] >= CommitThreshold) {
                        Array.Copy(pal.ModelSpace, (b * slots + best) * Channels, x, (b * pixels + q) * Channels, Channels);
                    }
                }
            }
        }

        /// <summary>
        /// Runs the model on <paramref name="count"/> rows with <paramref name="text"/>, or with null on unconditional
        /// rows. An unconditional row hides its text tokens from every other token, so it runs with one hidden token
        /// instead of the caption: the result is the same, and the core attends over far fewer tokens.
        /// </summary>
        private async Task<(float[], float[])> RunAsync(float[] x, float[] selfCond, float t, float[] text, int length, bool transparent,
            PaletteInputs pal, int count, bool sync) {
            var arch = Config.Architecture;
            int n = arch.Size, rows = count;
            int slots = pal?.Slots ?? RDFlowPalette.Bucket(0);
            int features = 3 + 6 * arch.ColourFreqs;
            if (text == null) {
                length = 1;
            }
            var textRows = new float[rows * length * arch.TextDim];
            var maskRows = new float[rows * length];
            if (text != null) {
                for (int b = 0; b < count; b++) {
                    Array.Copy(text, 0, textRows, b * text.Length, text.Length);
                    Array.Fill(maskRows, 1f, b * length, length);
                }
            }
            using var sampleT = new Tensor<float>(new TensorShape(rows, n, n, Channels), x);
            using var selfCondT = new Tensor<float>(new TensorShape(rows, n, n, Channels), selfCond ?? new float[x.Length]);
            using var timestepT = new Tensor<float>(new TensorShape(rows), Enumerable.Repeat(t, rows).ToArray());
            using var textT = new Tensor<float>(new TensorShape(rows, length, arch.TextDim), textRows);
            using var maskT = new Tensor<float>(new TensorShape(rows, length), maskRows);
            using var bgT = new Tensor<int>(new TensorShape(rows), Enumerable.Repeat(transparent ? 2 : 1, rows).ToArray());
            using var featuresT = new Tensor<float>(new TensorShape(rows, slots, features), pal?.Features ?? new float[count * slots * features]);
            using var rampT = new Tensor<int>(new TensorShape(rows, slots), pal?.Ramp ?? new int[rows * slots]);
            using var levelT = new Tensor<float>(new TensorShape(rows, slots), pal?.Level ?? Enumerable.Repeat(0.5f, count * slots).ToArray());
            using var validT = new Tensor<float>(new TensorShape(rows, slots), pal?.Valid ?? new float[count * slots]);
            var (x0, logits) = await Model.ExecuteAsync(sampleT, selfCondT, timestepT, textT, maskT, bgT, featuresT, rampT, levelT, validT, sync);
            return (x0.DownloadToArray(), logits.DownloadToArray());
        }

        /// <summary>A standard normal noise of <paramref name="size"/> values from <paramref name="seed"/>.</summary>
        private static float[] Noise(int seed, int size) {
            var random = new System.Random(seed);
            var noise = new float[size];
            for (int i = 0; i < size; i += 2) {
                double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
                double r = Math.Sqrt(-2.0 * Math.Log(u1));
                noise[i] = (float)(r * Math.Cos(2 * Math.PI * u2));
                if (i + 1 < size) {
                    noise[i + 1] = (float)(r * Math.Sin(2 * Math.PI * u2));
                }
            }
            return noise;
        }

        public void Dispose() {
            Model?.Dispose();
            TextEncoder?.Dispose();
        }

        /// <summary>
        /// The palette inputs of the model for a batch, in <see cref="Slots"/> slots each (flow.py's palette_dict and
        /// bucket_palette), and the model-space value of transparent and of each slot.
        /// </summary>
        private sealed class PaletteInputs {
            public readonly int Slots;
            public readonly int[] Counts;
            public readonly float[] Features, Level, Valid, ModelSpace;
            public readonly int[] Ramp;

            public PaletteInputs(Color32[][] palettes, int freqs) {
                int count = palettes.Length, features = 3 + 6 * freqs;
                Counts = palettes.Select(c => Math.Min(c.Length, RDFlowPalette.MaxColours)).ToArray();
                Slots = RDFlowPalette.Bucket(Counts.Max());
                Features = new float[count * Slots * features];
                Ramp = new int[count * Slots];
                Level = Enumerable.Repeat(0.5f, count * Slots).ToArray();
                Valid = new float[count * Slots];
                ModelSpace = new float[count * (Slots + 1) * Channels];
                for (int b = 0; b < count; b++) {
                    var colours = palettes[b].Take(Counts[b]).ToArray();
                    var (ramp, level) = RDFlowPalette.Ramps(colours);
                    ModelSpace[b * (Slots + 1) * Channels + 3] = -1f;  // transparent: (0, 0, 0, -1)
                    for (int s = 0; s < colours.Length; s++) {
                        int slot = b * Slots + s;
                        RDFlowPalette.Features(colours[s], freqs, Features, slot * features);
                        Ramp[slot] = ramp[s];
                        Level[slot] = level[s];
                        Valid[slot] = 1f;
                        RDFlowPalette.ModelSpace(colours[s], ModelSpace, (b * (Slots + 1) + 1 + s) * Channels);
                    }
                }
            }
        }
    }

    public class RDFlowParameters {

        /// <summary>
        /// The caption. RD Flow 64 was trained on long, plain descriptions of 120 to 200 words; short captions work,
        /// but much worse. See the prompting guide of github.com/Retro-Diffusion/rd-flow-64.
        /// </summary>
        public string Prompt { get; set; }

        public int NumImages { get; set; } = 1;

        /// <summary>The seed of the first image; image i uses seed + i. Random when null.</summary>
        public int? Seed { get; set; }

        /// <summary>A transparent background (sprites), or an opaque one (scenes).</summary>
        public bool Transparent { get; set; } = true;

        /// <summary>Colours that every pixel must take, or null to let the model choose its palette.</summary>
        public Color32[] Palette { get; set; }

        /// <summary>The steps, 16 (the config's) when null.</summary>
        public int? NumInferenceSteps { get; set; }

        /// <summary>The classifier-free guidance, 4 (the config's) when null.</summary>
        public float? GuidanceScale { get; set; }

        /// <summary>
        /// The starting noise, (images, n, n, 4) values, instead of the noise of <see cref="Seed"/>.
        /// </summary>
        public float[] Noise { get; set; }

        /// <summary>Called after each step with the step, its t and the image (images, n, n, 4) in the model space.</summary>
        public Action<int, float, float[]> Callback { get; set; }
    }

    public class RDFlowOutput {
        public RDFlowImage[] Images { get; }
        public RDFlowOutput(RDFlowImage[] images) => Images = images;
    }

    /// <summary>
    /// One image of RD Flow: every pixel an exact palette colour or fully transparent.
    /// </summary>
    public class RDFlowImage {

        public int Size { get; }

        /// <summary>The pixels, row by row from the top.</summary>
        public Color32[] Pixels { get; }

        /// <summary>Per pixel, 0 for transparent or 1 + the index of its colour in <see cref="Palette"/>.</summary>
        public int[] Tokens { get; }

        public Color32[] Palette { get; }

        public int Seed { get; }

        public RDFlowImage(int size, Color32[] pixels, int[] tokens, Color32[] palette, int seed) {
            (Size, Pixels, Tokens, Palette, Seed) = (size, pixels, tokens, palette, seed);
        }

        /// <summary>A texture of the image, with point filtering. Destroy it when it is no longer needed.</summary>
        public Texture2D ToTexture() {
            var texture = new Texture2D(Size, Size, TextureFormat.RGBA32, false) { filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
            var flipped = new Color32[Pixels.Length];
            for (int y = 0; y < Size; y++) {
                Array.Copy(Pixels, y * Size, flipped, (Size - 1 - y) * Size, Size);
            }
            texture.SetPixels32(flipped);
            texture.Apply();
            return texture;
        }
    }
}
