using NUnit.Framework;
using System.Collections.Generic;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Runs the img2img pipeline of a tiny model on the input image of the official diffusers img2img fast tests.
    /// The noise comes from the Unity RNG and not from torch, so the output image cannot match diffusers.
    /// These tests compare the timestep schedule with diffusers' <c>get_timesteps</c>, and check that
    /// the pipeline runs and is deterministic.
    /// The reference data comes from tools/tiny_pipelines/make_tiny_pipelines.py.
    /// </summary>
    public abstract class TinyImg2ImgPipelineTest {

        /// <summary>The resource prefix of the reference data, e.g. "tiny_sd".</summary>
        protected abstract string Prefix { get; }
        protected abstract string Model { get; }
        protected abstract float GuidanceScale { get; }

        /// <summary>
        /// The input image of the official img2img fast tests:
        /// floats_tensor((1, 3, 32, 32), rng=random.Random(0)) / 2 + 0.5. It is the same for all pipelines.
        /// </summary>
        private const string ImageResource = "tiny_sd_img2img_image";
        private static readonly TensorShape ImageShape = new TensorShape(1, 3, 32, 32);

        private const int Steps = 2;
        private const float Strength = 0.8f;
        private const int Seed = 0;

        private IImage2ImagePipeline _pipeline;
        private readonly List<float> _timesteps = new List<float>();
        private float[] _latents;
        private float[] _image;
        private TensorShape _imageShape;

        [OneTimeSetUp]
        public void Generate() {
            _pipeline = AutoPipelineForImage2Image.FromPretrained(Model);
            using var output = Run((step, timestep, latents) => {
                _timesteps.Add(timestep);
                _latents = latents.DownloadToArray();
            });
            _image = output.Images.DownloadToArray();
            _imageShape = output.Images.shape;
        }

        [OneTimeTearDown]
        public void TearDown() {
            _pipeline?.Dispose();
        }

        private ImagePipelineOutput Run(PipelineCallback callback) {
            using Tensor<float> input = TestUtils.LoadTensorFromFile(ImageResource, ImageShape);
            return _pipeline.Generate(new Image2ImageParameters() {
                Prompt = TinyModels.Prompt,
                Image = input,
                Strength = Strength,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Seed = Seed,
                Callback = callback,
            });
        }

        [Test]
        public void Timesteps_MatchDiffusers() {
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_img2img_timesteps"), _timesteps.ToArray(), 1e-4f, "img2img timesteps");
        }

        /// <summary>
        /// The pipeline once added the noise with an Ops instance that it never executed, which left the latents at zero.
        /// </summary>
        [Test]
        public void Latents_StartFromTheNoisedImage() {
            Assert.That(_latents, Has.Some.Not.EqualTo(0f));
        }

        [Test]
        public void Image_HasTheSizeOfTheInputImage() {
            Assert.That(_imageShape, Is.EqualTo(ImageShape));
        }

        [Test]
        public void Generate_GivesTheSameImageWhenRunAgain() {
            float[] latents = null;
            using var output = Run((step, timestep, stepLatents) => latents = stepLatents.DownloadToArray());
            float[] image = output.Images.DownloadToArray();
            TestUtils.AssertClose(_latents, latents, 1e-5f, "latents of the second run");
            TestUtils.AssertClose(_image, image, 1e-5f, "image of the second run");
        }

        [Test]
        public void Generate_ResizesAnImageNotAMultipleOfTheVaeScaleFactor() {
            // The VAE of the tiny pipelines downsamples by 2, so diffusers rounds 33 down to 32. (31 would round to 30:
            // latents of 15, which the UNet of an ONNX export cannot upsample back to 15.)
            using Tensor<float> input = new Tensor<float>(new TensorShape(1, 3, 33, 33));
            using var output = _pipeline.Generate(new Image2ImageParameters() {
                Prompt = TinyModels.Prompt,
                Image = input,
                NumInferenceSteps = Steps,
                Strength = Strength,
            });
            Assert.AreEqual(new TensorShape(1, 3, 32, 32), output.Images.shape);
        }
    }

    public class TinyImg2ImgPipelineTestSD : TinyImg2ImgPipelineTest {
        protected override string Prefix => "tiny_sd";
        protected override string Model => TinyModels.SD;
        protected override float GuidanceScale => 6f;
    }

    /// <summary>
    /// A texture as the input image: its bytes, top row first.
    /// </summary>
    public class PipelineImageInputTest {

        [Test]
        public void Texture_GivesItsBytesTopRowFirst() {
            var texture = new UnityEngine.Texture2D(4, 2, UnityEngine.TextureFormat.RGBA32, false, linear: false);
            // Texture rows start at the bottom: row 1 is the top row.
            texture.SetPixels32(new[] {
                new UnityEngine.Color32(0, 0, 0, 255), new UnityEngine.Color32(0, 0, 0, 255), new UnityEngine.Color32(0, 0, 0, 255), new UnityEngine.Color32(0, 0, 0, 255),
                new UnityEngine.Color32(255, 128, 0, 255), new UnityEngine.Color32(0, 0, 0, 255), new UnityEngine.Color32(0, 0, 0, 255), new UnityEngine.Color32(0, 0, 0, 255),
            });
            texture.Apply();
            using var ops = new Ops(BackendType.CPU);
            try {
                PipelineImageInput input = texture;
                Tensor<float> tensor = input.ToTensor(ops);
                Assert.That(tensor.shape, Is.EqualTo(new TensorShape(1, 3, 2, 4)));
                float[] values = tensor.DownloadToArray();
                Assert.That(values[0], Is.EqualTo(1f), "red of the top-left pixel");
                Assert.That(values[8], Is.EqualTo(128f / 255f).Within(1e-6f), "green of the top-left pixel");
                Assert.That(values[4], Is.EqualTo(0f), "red of the bottom-left pixel");
            } finally {
                UnityEngine.Object.DestroyImmediate(texture);
            }
        }
    }

    public class TinyImg2ImgPipelineTestSD2 : TinyImg2ImgPipelineTest {
        protected override string Prefix => "tiny_sd2";
        protected override string Model => TinyModels.SD2;
        protected override float GuidanceScale => 6f;
    }

    public class TinyImg2ImgPipelineTestSDXL : TinyImg2ImgPipelineTest {
        protected override string Prefix => "tiny_sdxl";
        protected override string Model => TinyModels.SDXL;
        protected override float GuidanceScale => 5f;
    }
}
