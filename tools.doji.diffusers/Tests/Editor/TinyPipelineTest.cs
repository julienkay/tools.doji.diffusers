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
        protected abstract string Model { get; }
        protected abstract TensorShape LatentsShape { get; }
        protected abstract int Size { get; }
        protected abstract float GuidanceScale { get; }
        protected virtual int Steps => 2;

        /// <summary>Loads the pipeline under test.</summary>
        protected virtual DiffusionPipeline Load() => DiffusionPipeline.FromPretrained(Model);

        /// <summary>
        /// The image slice the official diffusers test expects.
        /// </summary>
        protected abstract float[] OfficialSlice { get; }

        /// <summary>
        /// The tolerance of the official diffusers test (atol).
        /// </summary>
        protected virtual float OfficialTolerance => 1e-2f;

        protected DiffusionPipeline _pipeline;
        private readonly List<float[]> _steps = new List<float[]>();
        private float[] _image;
        private TensorShape _imageShape;

        [OneTimeSetUp]
        public void Generate() {
            _pipeline = Load();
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
        /// Slices of one query compute each attention row by row, which must give the same image.
        /// </summary>
        [Test]
        public void AttentionSlicing_GivesTheSameImage() {
            using var pipeline = Load();
            pipeline.EnableAttentionSlicing(maxScoreBytes: 1);
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
            Tensor<float> image = pipeline.Generate(new Parameters() {
                Prompt = TinyModels.Prompt,
                Width = Size,
                Height = Size,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Latents = latents,
            });
            TestUtils.AssertClose(_image, image.DownloadToArray(), 1e-4f, "image with attention slicing");
        }

        /// <summary>
        /// The flash attention kernel computes the softmax of each row in tiles, which must give the same image.
        /// </summary>
        [Test]
        public void FlashAttention_GivesTheSameImage() {
            using var pipeline = Load();
            pipeline.EnableFlashAttention();
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
            Tensor<float> image = pipeline.Generate(new Parameters() {
                Prompt = TinyModels.Prompt,
                Width = Size,
                Height = Size,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Latents = latents,
            });
            TestUtils.AssertClose(_image, image.DownloadToArray(), 1e-4f, "image with flash attention");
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

        /// <summary>
        /// <c>rescale_noise_cfg</c> of diffusers, with the <c>guidance_rescale</c> of the reference run.
        /// </summary>
        [Test]
        public void Latents_MatchDiffusersWithGuidanceRescale() {
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
            var steps = new List<float[]>();
            _pipeline.Generate(new Parameters() {
                Prompt = TinyModels.Prompt,
                Width = Size,
                Height = Size,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                GuidanceRescale = 0.7f,
                Latents = latents,
                Callback = (step, timestep, stepLatents) => steps.Add(stepLatents.DownloadToArray()),
            });
            Assert.That(steps.Count, Is.EqualTo(Steps));
            for (int i = 0; i < Steps; i++) {
                TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_guidance_rescale_step_{i}"), steps[i], 1e-3f, $"latents after step {i}");
            }
        }

        [Test]
        public void Image_MatchesDiffusers() {
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_image_slice"), ImageSlice(), 1e-3f, "image slice");
        }

        [Test]
        public void Image_MatchesTheOfficialDiffusersTest() {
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
    /// Stable Diffusion 1.x. Same inputs as test_stable_diffusion_ddim of diffusers'
    /// tests/pipelines/stable_diffusion/test_stable_diffusion.py: 64x64, 2 steps, guidance 6.0,
    /// latents from torch.Generator("cpu").manual_seed(0).
    /// </summary>
    public class TinyPipelineTestSD : TinyPipelineTest {
        protected override string Prefix => "tiny_sd";
        protected override string Model => TinyModels.SD;
        protected override TensorShape LatentsShape => new TensorShape(1, 4, 32, 32);
        protected override int Size => 64;
        protected override float GuidanceScale => 6f;
        protected override float[] OfficialSlice => new[] { 0.1641f, 0.4640f, 0.4864f, 0.2683f, 0.3652f, 0.4507f, 0.5290f, 0.3307f, 0.3977f };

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
    /// tests/pipelines/stable_diffusion_2/test_stable_diffusion.py: 64x64, 2 steps, guidance 6.0.
    /// </summary>
    public class TinyPipelineTestSD2 : TinyPipelineTest {
        protected override string Prefix => "tiny_sd2";
        protected override string Model => TinyModels.SD2;
        protected override TensorShape LatentsShape => new TensorShape(1, 4, 32, 32);
        protected override int Size => 64;
        protected override float GuidanceScale => 6f;
        protected override float[] OfficialSlice => new[] { 0.5679f, 0.6010f, 0.5052f, 0.5159f, 0.5389f, 0.4739f, 0.5074f, 0.4872f, 0.4843f };
    }

    /// <summary>
    /// Stable Diffusion XL. Same inputs as test_stable_diffusion_xl_euler of diffusers'
    /// tests/pipelines/stable_diffusion_xl/test_stable_diffusion_xl.py: 64x64, 2 steps, guidance 5.0.
    /// </summary>
    public class TinyPipelineTestSDXL : TinyPipelineTest {
        protected override string Prefix => "tiny_sdxl";
        protected override string Model => TinyModels.SDXL;
        protected override TensorShape LatentsShape => new TensorShape(1, 4, 32, 32);
        protected override int Size => 64;
        protected override float GuidanceScale => 5f;
        protected override float[] OfficialSlice => new[] { 0.5556f, 0.5318f, 0.4649f, 0.4321f, 0.4824f, 0.4624f, 0.5183f, 0.4981f, 0.4692f };
    }

    /// <summary>
    /// Stable Diffusion XL from one checkpoint file with the tensor names of Stability AI, as diffusers'
    /// <c>from_single_file</c> loads it. The weights are those of <see cref="TinyPipelineTestSDXL"/>, so the
    /// reference data is the same.
    /// </summary>
    public class TinyPipelineTestSDXLSingleFile : TinyPipelineTestSDXL {
        protected override DiffusionPipeline Load() => StableDiffusionXLPipeline.FromSingleFile(
            TinyModels.SDXLSingleFile, TinyModels.SDXLSingleFileName, config: TinyModels.SDXLSingleFile);
    }
}
