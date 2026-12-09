using Doji.AI.Transformers;
using NUnit.Framework;
using System.Linq;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// RD Flow 64 against rdflow (github.com/Retro-Diffusion/rd-flow-64): a tiny random PixelFlowModel on a 16 x 16
    /// grid and the tiny random Qwen3-VL language model of <see cref="TinyModels.Flux3KleinGguf"/>. The files and the
    /// reference data come from tools/tiny_pipelines/make_tiny_rd_flow.py, and the files are in
    /// <see cref="TinyModels.RDFlow"/>.
    /// </summary>
    public class TinyRDFlowTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private const string Caption = "A small red potion bottle with a cork, a white highlight and a dark outline.";

        private static int[] Ints(string name) => TestUtils.LoadFromFile(name).Select(v => (int)v).ToArray();

        private static Color32[] Colours(string name) {
            var v = Ints(name);
            return Enumerable.Range(0, v.Length / 3).Select(i => new Color32((byte)v[3 * i], (byte)v[3 * i + 1], (byte)v[3 * i + 2], 255)).ToArray();
        }

        private static PreTrainedTokenizerBase Tokenizer() {
            var files = ModelRepository.Open(TinyModels.Flux2Klein);
            return Qwen2Tokenizer.FromTokenizerJson(SyncTask.Run(files.ReadTextAsync("tokenizer/tokenizer.json")),
                TokenizerConfig.Deserialize(SyncTask.Run(files.ReadTextAsync("tokenizer/tokenizer_config.json"))));
        }

        private static RDFlowPipeline Pipeline() => SyncTask.Run(RDFlowPipeline.LoadAsync(TinyModels.RDFlow, "tiny-rd-flow.safetensors",
            TinyModels.RDFlow, "tiny_qwen3vl_text_encoder.gguf", Tokenizer(), true, Backend, null, default));

        [Test]
        public void Ramps_MatchRdflow() {
            var (ramp, level) = RDFlowPalette.Ramps(Colours("rd_flow_forward_palette"));
            CollectionAssert.AreEqual(Ints("rd_flow_forward_palette_ramp"), ramp, "ramps");
            TestUtils.AssertClose(TestUtils.LoadFromFile("rd_flow_forward_palette_level"), level, 1e-6f, "levels");
        }

        /// <summary>The palette that rdflow extracts from the model's guess in the sampler test.</summary>
        [Test]
        public void ExtractPalette_MatchesRdflow() {
            float[] x = TestUtils.LoadFromFile("rd_flow_extract_input");
            var palette = RDFlowPalette.Extract(x, 0, x.Length / 4);
            CollectionAssert.AreEqual(Ints("rd_flow_extract_palette"), palette.SelectMany(c => new int[] { c.r, c.g, c.b }));
        }

        /// <summary>
        /// One guided forward pass: a conditional row with two padding tokens and an unconditional row, a palette,
        /// a self-conditioning input.
        /// </summary>
        [Test]
        public void Model_MatchesRdflow() {
            using var pipeline = Pipeline();
            var arch = pipeline.Config.Architecture;
            int n = arch.Size, features = 3 + 6 * arch.ColourFreqs;
            float[] Twice(float[] v) => v.Concat(v).ToArray();
            var colours = Colours("rd_flow_forward_palette");
            int k = colours.Length;
            var (ramp, level) = RDFlowPalette.Ramps(colours);
            var featureValues = new float[k * features];
            for (int s = 0; s < k; s++) {
                RDFlowPalette.Features(colours[s], arch.ColourFreqs, featureValues, s * features);
            }
            float[] text = TestUtils.LoadFromFile("rd_flow_forward_text");
            int length = text.Length / arch.TextDim;
            float[] mask = TestUtils.LoadFromFile("rd_flow_forward_text_mask").Concat(new float[length]).ToArray();

            using var sample = new Tensor<float>(new TensorShape(2, n, n, 4), Twice(TestUtils.LoadFromFile("rd_flow_forward_sample")));
            using var selfCond = new Tensor<float>(new TensorShape(2, n, n, 4), Twice(TestUtils.LoadFromFile("rd_flow_forward_self_cond")));
            using var timestep = new Tensor<float>(new TensorShape(2), new[] { 0.4f, 0.4f });
            using var textT = new Tensor<float>(new TensorShape(2, length, arch.TextDim), Twice(text));
            using var maskT = new Tensor<float>(new TensorShape(2, length), mask);
            using var bg = new Tensor<int>(new TensorShape(2), new[] { 2, 2 });
            using var featuresT = new Tensor<float>(new TensorShape(2, k, features), Twice(featureValues));
            using var rampT = new Tensor<int>(new TensorShape(2, k), ramp.Concat(ramp).ToArray());
            using var levelT = new Tensor<float>(new TensorShape(2, k), Twice(level));
            using var validT = new Tensor<float>(new TensorShape(2, k), Enumerable.Repeat(1f, 2 * k).ToArray());
            var (x0, logits) = SyncTask.Run(pipeline.Model.ExecuteAsync(sample, selfCond, timestep, textT, maskT, bg, featuresT, rampT, levelT, validT, sync: true));
            TestUtils.AssertClose(TestUtils.LoadFromFile("rd_flow_forward_output"), x0.DownloadToArray(), 1e-3f, "predicted image");
            TestUtils.AssertClose(TestUtils.LoadFromFile("rd_flow_forward_logits"), logits.DownloadToArray(), 1e-3f, "pointer logits");
        }

        [Test]
        public void TextEncoder_MatchesRdflow() {
            using var pipeline = Pipeline();
            CollectionAssert.AreEqual(Ints("rd_flow_text_input_ids"), pipeline.Tokenize(Caption), "token ids");
            var features = SyncTask.Run(pipeline.EncodeAsync(Caption, sync: true));
            TestUtils.AssertClose(TestUtils.LoadFromFile("rd_flow_text_features"), features, 1e-4f, "text features");
        }

        /// <summary>
        /// rdflow's sampler from the same noise: 16 guided steps, the palette extracted from the model's guess, then the
        /// pointer head.
        /// </summary>
        [Test]
        public void Pipeline_MatchesRdflow() {
            // Only the steps before the palette: the GPU and torch on the CPU drift apart by about 1e-3, which guidance
            // 4 grows. The palette that the next step extracts bins the colours, so the drift can move a colour, and
            // the random model then draws another image. ExtractPalette_MatchesRdflow checks the extraction, and
            // Pipeline_LockedPalette_MatchesRdflow the steps with a palette.
            AssertMatches("rd_flow_sample", null, 14, 0f);
        }

        /// <summary>rdflow's sampler with a locked palette.</summary>
        [Test]
        public void Pipeline_LockedPalette_MatchesRdflow() {
            var palette = new[] { "1a1c2c", "5d275d", "b13e53", "ef7d57", "ffcd75", "a7f070", "38b764", "257179",
                "29366f", "3b5dc9", "41a6f6", "73eff7", "f4f4f4", "94b0c2", "566c86", "333c57" }
                .Select(h => (Color32)(ColorUtility.TryParseHtmlString("#" + h, out var c) ? c : default)).ToArray();
            AssertMatches("rd_flow_locked", palette, 15, 0.9f);
        }

        private static void AssertMatches(string name, Color32[] lockedPalette, int checkedSteps, float pixelShare) {
            using var pipeline = Pipeline();
            var steps = new System.Collections.Generic.List<float[]>();
            var output = pipeline.Generate(new RDFlowParameters {
                Prompt = Caption,
                NumImages = 2,
                Palette = lockedPalette,
                Noise = TestUtils.LoadFromFile("rd_flow_sample_noise"),
                Callback = (step, t, x) => steps.Add((float[])x.Clone()),
            });
            float[] expectedSteps = TestUtils.LoadFromFile(name + "_steps");
            int size = steps[0].Length;
            for (int i = 0; i < checkedSteps; i++) {
                TestUtils.AssertClose(expectedSteps.Skip(i * size).Take(size).ToArray(), steps[i], 1e-2f, $"image after step {i}");
            }
            var expectedPalette = Ints(name + "_palette");
            var expectedTokens = Ints(name + "_tokens");
            int pixels = output.Images[0].Tokens.Length;
            for (int b = 0; b < 2; b++) {
                var image = output.Images[b];
                int same = 0;
                for (int q = 0; q < pixels; q++) {
                    int token = expectedTokens[b * pixels + q];
                    var c = image.Pixels[q];
                    bool equal = token == 0
                        ? c.a == 0
                        : c.a == 255 && Enumerable.Range(0, 3).All(k => expectedPalette[(b * 256 + token - 1) * 3 + k] == c[k]);
                    same += equal ? 1 : 0;
                }
                Assert.That(same, Is.GreaterThanOrEqualTo((int)(pixels * pixelShare)), $"pixels of image {b} like rdflow's");
            }
        }
    }
}
