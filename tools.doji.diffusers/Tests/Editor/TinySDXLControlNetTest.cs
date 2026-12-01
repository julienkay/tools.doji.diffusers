using NUnit.Framework;
using System.Collections.Generic;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Runs <see cref="StableDiffusionXLControlNetPipeline"/> on <see cref="TinyModels.SDXLControlNet"/> and
    /// <see cref="TinyModels.SDXLControlNetModel"/> with the latents of diffusers, and compares each step with diffusers.
    /// The reference data comes from tools/tiny_pipelines/make_tiny_safetensors.py.
    /// </summary>
    public class TinySDXLControlNetTest {

        private const string Prefix = "tiny_sdxl_controlnet";
        private const int Steps = 2;
        private const float GuidanceScale = 6.0f;

        private StableDiffusionXLControlNetPipeline _pipeline;

        [OneTimeSetUp]
        public void Load() {
            var controlnet = ControlNetModel.FromPretrained(TinyModels.SDXLControlNetModel);
            _pipeline = StableDiffusionXLControlNetPipeline.FromPretrained(TinyModels.SDXLControlNet, controlnet);
        }

        [OneTimeTearDown]
        public void TearDown() {
            _pipeline?.Dispose();
        }

        public static readonly object[] Cases = {
            new object[] { "default", new StableDiffusionXLControlNetParameters() },
            new object[] { "guess", new StableDiffusionXLControlNetParameters { GuessMode = true } },
            new object[] { "scale", new StableDiffusionXLControlNetParameters { ControlnetConditioningScale = 0.5f, ControlGuidanceEnd = 0.5f } },
        };

        [TestCaseSource(nameof(Cases))]
        public void Latents_MatchDiffusers(string name, StableDiffusionXLControlNetParameters parameters) {
            AssertMatchesDiffusers(_pipeline, name, parameters);
        }

        /// <summary>With model CPU offload, the UNet and the ControlNet stay on the GPU together; the result is the same.</summary>
        [Test]
        public void Latents_WithModelCpuOffload_MatchDiffusers() {
            var controlnet = ControlNetModel.FromPretrained(TinyModels.SDXLControlNetModel);
            using var pipeline = StableDiffusionXLControlNetPipeline.FromPretrained(TinyModels.SDXLControlNet, controlnet);
            pipeline.EnableModelCpuOffload();
            AssertMatchesDiffusers(pipeline, "default", new StableDiffusionXLControlNetParameters());
        }

        private static void AssertMatchesDiffusers(StableDiffusionXLControlNetPipeline pipeline, string name, StableDiffusionXLControlNetParameters parameters) {
            using Tensor<float> image = TestUtils.LoadTensorFromFile($"{Prefix}_image", new TensorShape(1, 3, 64, 64));
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", new TensorShape(1, 4, 32, 32));
            var steps = new List<float[]>();
            parameters.Prompt = TinyModels.Prompt;
            parameters.Image = image;
            parameters.Latents = latents;
            parameters.NumInferenceSteps = Steps;
            parameters.GuidanceScale = GuidanceScale;
            parameters.Callback = (step, timestep, stepLatents) => steps.Add(stepLatents.DownloadToArray());
            using var result = pipeline.Generate(parameters);
            Tensor<float> output = result.Images;

            Assert.That(steps.Count, Is.EqualTo(Steps));
            for (int i = 0; i < Steps; i++) {
                TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_{name}_step_{i}"), steps[i], 1e-3f, $"latents after step {i}");
            }
            float[] pixels = output.DownloadToArray();
            TensorShape shape = output.shape;
            var slice = new float[9];
            for (int y = 0; y < 3; y++) {
                for (int x = 0; x < 3; x++) {
                    int h = shape[2] - 3 + y, w = shape[3] - 3 + x;
                    slice[y * 3 + x] = pixels[((shape[1] - 1) * shape[2] + h) * shape[3] + w];
                }
            }
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_{name}_image_slice"), slice, 1e-3f, "image slice");
        }

        [Test]
        public void ControlNet_MatchesDiffusers() {
            float t = TestUtils.LoadFromFile($"{Prefix}_controlnet_timestep")[0];
            using var timestep = new Tensor<float>(new TensorShape(1), new[] { t });
            using Tensor<float> sample = TestUtils.LoadTensorFromFile($"{Prefix}_controlnet_sample", new TensorShape(1, 4, 32, 32));
            using Tensor<float> promptEmbeds = TestUtils.LoadTensorFromFile($"{Prefix}_controlnet_prompt_embeds", new TensorShape(1, 77, 64));
            using Tensor<float> pooled = TestUtils.LoadTensorFromFile($"{Prefix}_controlnet_pooled_prompt_embeds", new TensorShape(1, 32));
            using Tensor<float> image = TestUtils.LoadTensorFromFile($"{Prefix}_image", new TensorShape(1, 3, 64, 64));
            using var timeIds = new Tensor<float>(new TensorShape(1, 6), new[] { 64f, 64f, 0f, 0f, 64f, 64f });

            var (down, mid) = _pipeline.Controlnet.ExecuteAsync(sample, timestep, promptEmbeds, image, pooled, timeIds, sync: true).Result;
            Assert.That(down.Length, Is.EqualTo(6));
            for (int i = 0; i < down.Length; i++) {
                TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_controlnet_down_{i}"), down[i].DownloadToArray(), 1e-3f, $"down residual {i}");
            }
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_controlnet_mid"), mid.DownloadToArray(), 1e-3f, "mid residual");
        }

        [Test]
        public void ResidualScales_InGuessMode_FollowLogspace() {
            float[] scales = StableDiffusionXLControlNetPipeline.ResidualScales(6, 0.5f, guess: true);
            Assert.That(scales.Length, Is.EqualTo(7));
            Assert.That(scales[0], Is.EqualTo(0.05f).Within(1e-6f));
            Assert.That(scales[6], Is.EqualTo(0.5f).Within(1e-6f));
        }
    }
}
