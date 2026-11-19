using NUnit.Framework;
using System;
using System.Collections.Generic;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Runs a tiny pipeline with fixed initial latents and compares it with the diffusers library:
    /// the latents after each denoising step and a slice of the output image.
    /// The reference data comes from tools/tiny_pipelines/make_tiny_pipelines.py.
    /// </summary>
    public abstract class TinyPipelineTest {

        /// <summary>The resource prefix of the reference data, e.g. "tiny_sd".</summary>
        protected abstract string Prefix { get; }
        protected abstract DiffusionModel Model { get; }
        protected abstract TensorShape LatentsShape { get; }
        protected abstract int Size { get; }
        protected abstract float GuidanceScale { get; }
        protected virtual int Steps => 2;

        /// <summary>
        /// The image slice the official diffusers test expects, or null if that test has no such slice.
        /// </summary>
        protected virtual float[] OfficialSlice => null;
        protected virtual float OfficialTolerance => 1e-2f;

        protected DiffusionPipeline _pipeline;
        private readonly List<float[]> _steps = new List<float[]>();
        private float[] _image;
        private TensorShape _imageShape;

        [OneTimeSetUp]
        public void Generate() {
            _pipeline = DiffusionPipeline.FromPretrained(Model);
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
            Tensor<float> image = _pipeline.Generate(new Parameters() {
                Prompt = TinyModels.Prompt,
                Width = Size,
                Height = Size,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Latents = latents,
                Callback = (step, timestep, stepLatents) => _steps.Add(stepLatents.DownloadToArray()),
            });
            _image = image.DownloadToArray();
            _imageShape = image.shape;
        }

        [OneTimeTearDown]
        public void TearDown() {
            _pipeline?.Dispose();
        }

        [Test]
        public void Latents_MatchDiffusersAfterEachStep() {
            Assert.That(_steps.Count, Is.EqualTo(Steps));
            for (int i = 0; i < Steps; i++) {
                TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_step_{i}"), _steps[i], 1e-3f, $"latents after step {i}");
            }
        }

        /// <summary>
        /// A second run of the same pipeline must not depend on tensors the first run freed.
        /// </summary>
        [Test]
        public void Generate_GivesTheSameLatentsWhenRunAgain() {
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
            float[] firstStep = null;
            _pipeline.Generate(new Parameters() {
                Prompt = TinyModels.Prompt,
                Width = Size,
                Height = Size,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Latents = latents,
                Callback = (step, timestep, stepLatents) => firstStep ??= stepLatents.DownloadToArray(),
            });
            TestUtils.AssertClose(_steps[0], firstStep, 1e-5f, "latents after step 0 of the second run");
        }

        [Test]
        public void Image_MatchesDiffusers() {
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_image_slice"), ImageSlice(), 1e-3f, "image slice");
        }

        [Test]
        public void Image_MatchesTheOfficialDiffusersTest() {
            if (OfficialSlice == null) {
                Assert.Ignore("The official diffusers test of this pipeline has no expected image slice.");
            }
            TestUtils.AssertClose(OfficialSlice, ImageSlice(), OfficialTolerance, "image slice of the official diffusers test");
        }

        /// <summary>
        /// The slice the official diffusers tests compare: the last channel of the bottom-right 3x3 pixels.
        /// </summary>
        private float[] ImageSlice() {
            Assert.That(_imageShape.rank, Is.EqualTo(4), $"image shape {_imageShape}");
            int channels = _imageShape[1], height = _imageShape[2], width = _imageShape[3];
            var slice = new float[9];
            int c = channels - 1;
            for (int y = 0; y < 3; y++) {
                for (int x = 0; x < 3; x++) {
                    slice[y * 3 + x] = _image[(c * height + height - 3 + y) * width + width - 3 + x];
                }
            }
            return slice;
        }
    }

    /// <summary>
    /// Stable Diffusion 1.x. Same inputs as test_pipeline_default_ddim of diffusers'
    /// OnnxStableDiffusionPipelineFastTests: 512x512, 2 steps, guidance 7.5, latents from np.random.RandomState(0).
    /// </summary>
    public class TinyPipelineTestSD : TinyPipelineTest {
        protected override string Prefix => "tiny_sd";
        protected override DiffusionModel Model => TinyModels.SD;
        protected override TensorShape LatentsShape => new TensorShape(1, 4, 64, 64);
        protected override int Size => 512;
        protected override float GuidanceScale => 7.5f;
        protected override float[] OfficialSlice => new[] { 0.65072f, 0.58492f, 0.48219f, 0.55521f, 0.53180f, 0.55939f, 0.50697f, 0.39800f, 0.46455f };

        [Test]
        public void Generate_RejectsANullPrompt() {
            Assert.Throws<ArgumentException>(() => _pipeline.Generate(prompt: null));
        }

        [Test]
        public void Img2Img_RejectsANullImage() {
            var img2img = _pipeline.As<IImg2ImgPipeline>();
            Assert.Throws<ArgumentException>(() => img2img.Generate("test", null));
        }
    }

    /// <summary>
    /// Stable Diffusion 2.x. Same inputs as test_stable_diffusion_ddim of diffusers'
    /// StableDiffusion2PipelineFastTests: 64x64, 2 steps, guidance 6.0, latents from torch.Generator("cpu").manual_seed(0).
    /// </summary>
    /// <remarks>
    /// The diffusers version that made the reference data differs from the official slice by up to 0.0123,
    /// so that comparison allows 2e-2.
    /// </remarks>
    public class TinyPipelineTestSD2 : TinyPipelineTest {
        protected override string Prefix => "tiny_sd2";
        protected override DiffusionModel Model => TinyModels.SD2;
        protected override TensorShape LatentsShape => new TensorShape(1, 4, 32, 32);
        protected override int Size => 64;
        protected override float GuidanceScale => 6f;
        protected override float[] OfficialSlice => new[] { 0.5679f, 0.6010f, 0.5052f, 0.5159f, 0.5389f, 0.4739f, 0.5074f, 0.4872f, 0.4843f };
        protected override float OfficialTolerance => 2e-2f;
    }

    /// <summary>
    /// Stable Diffusion XL: 64x64, 2 steps, guidance 5.0. The reference data comes from diffusers'
    /// StableDiffusionXLPipeline with the torch weights of the same repository.
    /// </summary>
    public class TinyPipelineTestSDXL : TinyPipelineTest {
        protected override string Prefix => "tiny_sdxl";
        protected override DiffusionModel Model => TinyModels.SDXL;
        protected override TensorShape LatentsShape => new TensorShape(1, 4, 32, 32);
        protected override int Size => 64;
        protected override float GuidanceScale => 5f;
    }
}
