using NUnit.Framework;
using System;
using System.Linq;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Runs <see cref="MarigoldDepthPipeline"/> on <see cref="TinyModels.Marigold"/> with the latents of diffusers, and
    /// compares each step with diffusers. The ensemble cases follow diffusers with the alignment in float64 (see
    /// internal-docs/pipelines.md). The reference data comes from tools/tiny_pipelines/make_tiny_safetensors.py.
    /// </summary>
    public class TinyMarigoldTest {

        private const string Prefix = "tiny_marigold";

        private MarigoldDepthPipeline _pipeline;

        [OneTimeSetUp]
        public void Load() {
            _pipeline = MarigoldDepthPipeline.FromPretrained(TinyModels.Marigold);
        }

        [OneTimeTearDown]
        public void TearDown() {
            _pipeline?.Dispose();
        }

        public static readonly object[] Cases = {
            new object[] { "native", 32, 32, new MarigoldDepthParameters { ProcessingResolution = 0 } },
            new object[] { "p16", 32, 32, new MarigoldDepthParameters { ProcessingResolution = 16 } },
            new object[] { "p16_bicubic", 32, 32, new MarigoldDepthParameters {
                ProcessingResolution = 16, ResampleMethodInput = ResampleMethod.Bicubic, ResampleMethodOutput = ResampleMethod.NearestExact } },
            new object[] { "p16_unmatched", 32, 32, new MarigoldDepthParameters { ProcessingResolution = 16, MatchInputResolution = false } },
            new object[] { "padded", 32, 21, new MarigoldDepthParameters { ProcessingResolution = 0 } },
            new object[] { "e3_mean", 32, 32, new MarigoldDepthParameters {
                ProcessingResolution = 0, EnsembleSize = 3, EnsemblingOptions = new EnsemblingOptions { Reduction = EnsemblingOptions.ReductionMethod.Mean } } },
            new object[] { "e4_median_b2", 32, 32, new MarigoldDepthParameters { ProcessingResolution = 0, EnsembleSize = 4, BatchSize = 2, OutputUncertainty = true } },
        };

        [TestCaseSource(nameof(Cases))]
        public void Prediction_MatchesDiffusers(string name, int height, int width, MarigoldDepthParameters parameters) {
            using Tensor<float> image = TestUtils.LoadTensorFromFile($"{Prefix}_{name}_image", new TensorShape(1, 3, height, width));

            // The preprocessed image: normalized, resized, padded.
            var (processed, _, _) = _pipeline.ImageProcessor.Preprocess(image, parameters.ProcessingResolution,
                parameters.ResampleMethodInput ?? ResampleMethod.Bilinear);
            TensorShape processedShape = processed.shape;
            using (processed) {
                TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_{name}_preprocessed"), processed.DownloadToArray(), 1e-5f, "preprocessed image");
            }

            int ensemble = parameters.EnsembleSize ?? 1;
            var latentShape = new TensorShape(ensemble, 4, processedShape[2] / _pipeline.VaeScaleFactor, processedShape[3] / _pipeline.VaeScaleFactor);
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_{name}_latents", latentShape);
            parameters.Image = image;
            parameters.Latents = latents;
            parameters.NumInferenceSteps = 1;
            using var output = _pipeline.Generate(parameters);
            Tensor<float> prediction = output.Prediction;

            int[] shape = Array.ConvertAll(TestUtils.LoadFromFile($"{Prefix}_{name}_prediction_shape"), v => (int)v);
            Assert.That(prediction.shape, Is.EqualTo(new TensorShape(shape)), "prediction shape");
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_{name}_prediction"), prediction.DownloadToArray(), 1e-3f, "prediction");
            if (parameters.OutputUncertainty == true) {
                TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_{name}_uncertainty"), output.Uncertainty.DownloadToArray(), 1e-3f, "uncertainty");
            } else {
                Assert.That(output.Uncertainty, Is.Null);
            }
        }

        [Test]
        public void VaeEncoder_MatchesDiffusers() {
            using Tensor<float> image = TestUtils.LoadTensorFromFile($"{Prefix}_native_image", new TensorShape(1, 3, 32, 32));
            float[] normalized = Array.ConvertAll(image.DownloadToArray(), v => v * 2f - 1f);
            using var input = new Tensor<float>(image.shape, normalized);
            Tensor<float> latent = _pipeline.VaeEncoder.Execute(input);
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_vae_encoder_output"), latent.DownloadToArray(), 1e-4f, "latent mode");
        }

        [Test]
        public void TextEncoder_EncodesTheEmptyPromptLikeDiffusers() {
            int[] ids = _pipeline.Tokenizer.Encode("", padding: Doji.AI.Transformers.Padding.None, maxLength: _pipeline.Tokenizer.ModelMaxLength,
                truncation: Doji.AI.Transformers.Truncation.LongestFirst).InputIds.ToArray();
            using var inputIds = new Tensor<int>(new TensorShape(1, ids.Length), ids);
            var output = _pipeline.TextEncoder.Execute(inputIds)[0] as Tensor<float>;
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_empty_text_embedding"), output.DownloadToArray(), 1e-4f, "empty text embedding");
        }

        /// <summary>The UNet and one LCM step on the image latent and the latents of the native case.</summary>
        [Test]
        public void UnetAndScheduler_MatchDiffusers() {
            float[] embedding = TestUtils.LoadFromFile($"{Prefix}_empty_text_embedding");
            using var text = new Tensor<float>(new TensorShape(1, embedding.Length / 32, 32), embedding);
            float[] imageLatent = Array.ConvertAll(TestUtils.LoadFromFile($"{Prefix}_vae_encoder_output"), v => v * 0.18215f);
            float[] latents = TestUtils.LoadFromFile($"{Prefix}_native_latents");
            var sampleData = new float[imageLatent.Length + latents.Length];
            imageLatent.CopyTo(sampleData, 0);
            latents.CopyTo(sampleData, imageLatent.Length);
            using var sample = new Tensor<float>(new TensorShape(1, 8, 16, 16), sampleData);
            using var latentTensor = new Tensor<float>(new TensorShape(1, 4, 16, 16), latents);

            _pipeline.Scheduler.SetTimesteps(1);
            float t = _pipeline.Scheduler.Timesteps[0];
            Assert.That(t, Is.EqualTo(TestUtils.LoadFromFile($"{Prefix}_timestep")[0]), "timestep");
            using Tensor timestep = _pipeline.Unet.CreateTimestep(new TensorShape(1), t);
            Tensor<float> noise = _pipeline.Unet.Execute(sample, timestep, text);
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_unet_output"), noise.DownloadToArray(), 1e-3f, "unet output");
            Tensor<float> step = _pipeline.Scheduler.Step(new Scheduler.StepArgs(noise, t, latentTensor)).PrevSample;
            _pipeline._ops.ExecuteCommandBufferAndClear();
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_step_output"), step.DownloadToArray(), 1e-3f, "step output");
        }

        [Test]
        public void Generate_RejectsUncertaintyWithoutEnsemble() {
            using Tensor<float> image = TestUtils.LoadTensorFromFile($"{Prefix}_native_image", new TensorShape(1, 3, 32, 32));
            Assert.Throws<ArgumentException>(() => _pipeline.Generate(new MarigoldDepthParameters { Image = image, NumInferenceSteps = 1, ProcessingResolution = 0, OutputUncertainty = true }));
        }

        [Test]
        public void Generate_RejectsAnImageOutsideTheUnitRange() {
            using var image = new Tensor<float>(new TensorShape(1, 3, 16, 16), new float[3 * 16 * 16]);
            image[0, 0, 0, 0] = 2f;
            Assert.Throws<ArgumentException>(() => _pipeline.Generate(new MarigoldDepthParameters { Image = image, NumInferenceSteps = 1, ProcessingResolution = 0 }));
        }
    }
}
