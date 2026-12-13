using Doji.AI.Transformers;
using NUnit.Framework;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// The tiny FLUX.2 [klein] pipeline against diffusers: the tokenizer, each component against onnxruntime,
    /// and the whole pipeline with fixed initial latents. The dummy components of diffusers'
    /// tests/pipelines/flux2/test_pipeline_flux2_klein.py, 32x32, 2 steps, guidance 4.0.
    /// The reference data comes from tools/tiny_pipelines/make_tiny_pipelines.py.
    /// </summary>
    public class TinyFlux2Test {

        private const string Prefix = "tiny_flux2";
        private const int Size = 32;
        private const int Steps = 2;
        private const float GuidanceScale = 4f;
        private const BackendType Backend = BackendType.GPUCompute;
        private static readonly TensorShape LatentsShape = new TensorShape(1, 4, 16, 16);

        /// <summary>
        /// The texts of TOKENIZER_TEXTS in make_tiny_pipelines.py.
        /// </summary>
        private static readonly string[] TokenizerTexts = {
            "A painting of a squirrel eating a burger",
            "héllo wörld 123 4567  \n\n  x's ¿qué? 日本語 \U0001F642",
            "<|im_start|>user\nIt's   OK<|im_end|>\n<think>\n\n</think>\n\n",
            "  leading and trailing spaces  ",
            "CAPS I'LL WE'VE don't",
            "tabs\tand\r\nnewlines\n",
        };

        private Flux2KleinPipeline _pipeline;
        private readonly List<float[]> _steps = new List<float[]>();
        private float[] _image;
        private TensorShape _imageShape;

        [OneTimeSetUp]
        public void Generate() {
            _pipeline = Flux2KleinPipeline.FromPretrained(TinyModels.Flux2Klein, Backend);
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
            using var output = _pipeline.Generate(new Text2ImageParameters() {
                Prompt = TinyModels.Prompt,
                Width = Size,
                Height = Size,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Latents = latents,
                Callback = (step, timestep, stepLatents) => _steps.Add(stepLatents.DownloadToArray()),
            });
            _image = output.Images.DownloadToArray();
            _imageShape = output.Images.shape;
        }

        [OneTimeTearDown]
        public void TearDown() {
            _pipeline?.Dispose();
        }

        private static int[] Ints(string name) => TestUtils.LoadFromFile(name).Select(v => (int)v).ToArray();

        [Test]
        public void Tokenizer_MatchesTransformers([NUnit.Framework.Range(0, 5)] int text) {
            CollectionAssert.AreEqual(Ints($"qwen2_tokenizer_{text}"), _pipeline.Tokenizer.Encode(TokenizerTexts[text]).InputIds);
        }

        [Test]
        public void Tokenizer_PadsTheChatPromptLikeThePipeline() {
            string chat = $"<|im_start|>user\n{TinyModels.Prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            var encoding = _pipeline.Tokenizer.Encode(chat, padding: Padding.MaxLength, truncation: Truncation.LongestFirst,
                maxLength: Flux2KleinPipeline.MaxSequenceLength);
            CollectionAssert.AreEqual(Ints($"{Prefix}_prompt_input_ids"), encoding.InputIds);
            CollectionAssert.AreEqual(Ints($"{Prefix}_prompt_attention_mask"), encoding.AttentionMask);
        }

        [Test]
        public void TextEncoder_MatchesOnnxRuntime() {
            int length = Flux2KleinPipeline.MaxSequenceLength;
            using var ids = new Tensor<int>(new TensorShape(1, length), Ints($"{Prefix}_prompt_input_ids"));
            using var mask = new Tensor<int>(new TensorShape(1, length), Ints($"{Prefix}_prompt_attention_mask"));
            var output = SyncTask.Run(_pipeline.TextEncoder.ExecuteAsync(ids, mask, sync: true))[0] as Tensor<float>;
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_prompt_embeds"), output.DownloadToArray(), 1e-4f, "prompt embeddings");
        }

        /// <summary>
        /// Left padding and a prompt of padding only give attention rows whose keys are all masked. The export has
        /// no NaN guard after the softmax (see tools/flux2/flux2_onnx.py), so those rows must still give finite
        /// embeddings, and attention slicing and flash attention must give the same ones.
        /// </summary>
        [Test]
        public void TextEncoder_GivesNoNaNForMaskedRows([Values("left", "all", "holes")] string padding,
                                                        [Values("default", "sliced", "flash")] string attention) {
            int length = Flux2KleinPipeline.MaxSequenceLength;
            int[] mask = Enumerable.Range(0, length).Select(i => padding switch {
                "left" => i < length - 4 ? 0 : 1,
                "all" => 0,
                _ => i % 3 == 0 ? 1 : 0,
            }).ToArray();
            float[] expected = Encode(_pipeline, mask);
            Assert.That(expected.Any(float.IsNaN), Is.False, "NaN in the prompt embeddings");
            if (attention == "default") {
                return;
            }
            using var pipeline = Flux2KleinPipeline.FromPretrained(TinyModels.Flux2Klein, Backend);
            if (attention == "sliced") {
                pipeline.EnableAttentionSlicing(maxScoreBytes: 1);
            } else {
                pipeline.EnableFlashAttention();
            }
            TestUtils.AssertClose(expected, Encode(pipeline, mask), 1e-4f, $"prompt embeddings with {attention} attention");
        }

        private float[] Encode(Flux2KleinPipeline pipeline, int[] maskValues) {
            int length = maskValues.Length;
            using var ids = new Tensor<int>(new TensorShape(1, length), Ints($"{Prefix}_prompt_input_ids"));
            using var mask = new Tensor<int>(new TensorShape(1, length), maskValues);
            var output = SyncTask.Run(pipeline.TextEncoder.ExecuteAsync(ids, mask, sync: true))[0] as Tensor<float>;
            return output.DownloadToArray();
        }

        [Test]
        public void Transformer_MatchesOnnxRuntime() {
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_transformer_output"), RunTransformer(_pipeline.Transformer), 1e-4f, "transformer output");
        }

        /// <summary>
        /// The output of <paramref name="transformer"/> on the reference inputs of the first step.
        /// </summary>
        internal static float[] RunTransformer(Flux2Transformer transformer) {
            float[] latents = TestUtils.LoadFromFile($"{Prefix}_latents");
            int channels = LatentsShape[1], grid = LatentsShape[2], tokens = grid * grid;
            float[] packed = new float[latents.Length];
            int[] imgIds = new int[tokens * 4];
            for (int n = 0; n < tokens; n++) {
                for (int c = 0; c < channels; c++) {
                    packed[n * channels + c] = latents[c * tokens + n];
                }
                imgIds[n * 4 + 1] = n / grid;
                imgIds[n * 4 + 2] = n % grid;
            }
            int length = Flux2KleinPipeline.MaxSequenceLength;
            int[] txtIds = new int[length * 4];
            for (int l = 0; l < length; l++) {
                txtIds[l * 4 + 3] = l;
            }
            float[] embeds = TestUtils.LoadFromFile($"{Prefix}_prompt_embeds");
            using var hiddenStates = new Tensor<float>(new TensorShape(1, tokens, channels), packed);
            using var promptEmbeds = new Tensor<float>(new TensorShape(1, length, embeds.Length / length), embeds);
            using var timestep = new Tensor<float>(new TensorShape(1), TestUtils.LoadFromFile($"{Prefix}_transformer_timestep"));
            using var img = new Tensor<int>(new TensorShape(1, tokens, 4), imgIds);
            using var txt = new Tensor<int>(new TensorShape(1, length, 4), txtIds);
            Tensor<float> output = SyncTask.Run(transformer.ExecuteAsync(hiddenStates, promptEmbeds, timestep, img, txt, sync: true));
            return output.DownloadToArray();
        }

        [Test]
        public void VaeDecoder_MatchesOnnxRuntime() {
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
            Tensor<float> output = _pipeline.VaeDecoder.Execute(latents);
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_vae_decoder_output"), output.DownloadToArray(), 1e-4f, "decoded image");
        }

        [Test]
        public void Schedule_MatchesDiffusers() {
            CollectionAssert.AreEqual(TestUtils.LoadFromFile($"{Prefix}_timesteps"), _pipeline.Scheduler.Timesteps, new FloatArrayComparer(1e-3f));
            var scheduler = (FlowMatchEulerDiscreteScheduler)_pipeline.Scheduler;
            CollectionAssert.AreEqual(TestUtils.LoadFromFile($"{Prefix}_sigmas"), scheduler.Sigmas, new FloatArrayComparer(1e-6f));
        }

        [Test]
        public void Latents_MatchDiffusersAfterEachStep() {
            Assert.That(_steps.Count, Is.EqualTo(Steps));
            for (int i = 0; i < Steps; i++) {
                TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_step_{i}"), _steps[i], 1e-3f, $"latents after step {i}");
            }
        }

        [Test]
        public void Image_MatchesDiffusers() {
            int channels = _imageShape[1], height = _imageShape[2], width = _imageShape[3];
            var slice = new float[9];
            for (int y = 0; y < 3; y++) {
                for (int x = 0; x < 3; x++) {
                    slice[y * 3 + x] = _image[((channels - 1) * height + height - 3 + y) * width + width - 3 + x];
                }
            }
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_image_slice"), slice, 1e-3f, "image slice");
        }

        [Test]
        public void AttentionSlicing_GivesTheSameImage() {
            using var pipeline = Flux2KleinPipeline.FromPretrained(TinyModels.Flux2Klein, Backend);
            pipeline.EnableAttentionSlicing(maxScoreBytes: 1);
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
            using var output = pipeline.Generate(new Text2ImageParameters() {
                Prompt = TinyModels.Prompt,
                Width = Size,
                Height = Size,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Latents = latents,
            });
            TestUtils.AssertClose(_image, output.Images.DownloadToArray(), 1e-4f, "image with attention slicing");
        }

        /// <summary>
        /// The flash attention kernel computes the softmax of each row in tiles, which must give the same image.
        /// </summary>
        [Test]
        public void FlashAttention_GivesTheSameImage() {
            using var pipeline = Flux2KleinPipeline.FromPretrained(TinyModels.Flux2Klein, Backend);
            pipeline.EnableFlashAttention();
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
            using var output = pipeline.Generate(new Text2ImageParameters() {
                Prompt = TinyModels.Prompt,
                Width = Size,
                Height = Size,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Latents = latents,
            });
            TestUtils.AssertClose(_image, output.Images.DownloadToArray(), 1e-4f, "image with flash attention");
        }

        /// <summary>
        /// Two prompts with two images each, all from the same latents: the images come in the order
        /// [prompt 0, prompt 0, prompt 1, prompt 1], and each is the image of a run with that prompt alone.
        /// </summary>
        [Test]
        public void Generate_ABatchGivesTheImagesOfEachPrompt() {
            const string cat = "a cat";
            float[] catImage;
            using (Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape))
            using (var single = _pipeline.Generate(new Text2ImageParameters() {
                Prompt = cat, Width = Size, Height = Size, NumInferenceSteps = Steps, GuidanceScale = GuidanceScale, Latents = latents,
            })) {
                catImage = single.Images.DownloadToArray();
            }

            using Tensor<float> batchLatents = TestUtils.LoadBatchFromFile($"{Prefix}_latents", LatentsShape, 4);
            using var output = _pipeline.Generate(new Text2ImageParameters() {
                Prompt = new List<string> { TinyModels.Prompt, cat },
                NumImagesPerPrompt = 2,
                Width = Size,
                Height = Size,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Latents = batchLatents,
            });
            Assert.That(output.Images.shape[0], Is.EqualTo(4));
            float[] images = output.Images.DownloadToArray();
            TestUtils.AssertClose(_image, TestUtils.Item(images, 0, 4), 1e-4f, "image 0");
            TestUtils.AssertClose(_image, TestUtils.Item(images, 1, 4), 1e-4f, "image 1");
            TestUtils.AssertClose(catImage, TestUtils.Item(images, 2, 4), 1e-4f, "image 2");
            TestUtils.AssertClose(catImage, TestUtils.Item(images, 3, 4), 1e-4f, "image 3");
        }

        [Test]
        public void VaeTiling_GivesAnImageOfTheSameShape() {
            using var pipeline = Flux2KleinPipeline.FromPretrained(TinyModels.Flux2Klein, Backend);
            pipeline.VaeDecoder.UseTiling = true;
            pipeline.VaeDecoder.TileSize = Size / 2;
            using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
            using var output = pipeline.Generate(new Text2ImageParameters() {
                Prompt = TinyModels.Prompt,
                Width = Size,
                Height = Size,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Latents = latents,
            });
            Assert.AreEqual(_imageShape, output.Images.shape);
            Assert.That(output.Images.DownloadToArray(), Has.All.Matches<float>(v => !float.IsNaN(v)));
        }

        [TestCase(2)]
        [TestCase(3)]
        public void VaeTiling_OnTheGpu_GivesTheImageOfTheCpuBlend(int divisor) {
            using var pipeline = Flux2KleinPipeline.FromPretrained(TinyModels.Flux2Klein, Backend);
            pipeline.VaeDecoder.UseTiling = true;
            pipeline.VaeDecoder.TileSize = Size / divisor;
            var images = new float[2][];
            for (int run = 0; run < 2; run++) {
                pipeline.VaeDecoder.GpuTiling = run == 0;
                using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
                using var output = pipeline.Generate(new Text2ImageParameters() {
                    Prompt = TinyModels.Prompt,
                    Width = Size,
                    Height = Size,
                    NumInferenceSteps = Steps,
                    GuidanceScale = GuidanceScale,
                    Latents = latents,
                });
                images[run] = output.Images.DownloadToArray();
            }
            TestUtils.AssertClose(images[1], images[0], 1e-6f, "GPU tiles vs CPU tiles");
        }

        [TestCase(false, false)]
        [TestCase(false, true)]
        [TestCase(true, false)]
        [TestCase(true, true)]
        public void Offload_GivesTheSameImageEachRun(bool sequential, bool keepInRam) {
            using var pipeline = Flux2KleinPipeline.FromPretrained(TinyModels.Flux2Klein, Backend);
            if (sequential) {
                pipeline.EnableSequentialCpuOffload(keepInRam);
            } else {
                pipeline.EnableModelCpuOffload(keepInRam);
            }
            for (int run = 0; run < 2; run++) {
                using Tensor<float> latents = TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
                using var output = pipeline.Generate(new Text2ImageParameters() {
                    Prompt = TinyModels.Prompt,
                    Width = Size,
                    Height = Size,
                    NumInferenceSteps = Steps,
                    GuidanceScale = GuidanceScale,
                    Latents = latents,
                });
                TestUtils.AssertClose(_image, output.Images.DownloadToArray(), 1e-5f, $"image of run {run}");
            }
        }
    }

    /// <summary>
    /// <see cref="FlowMatchEulerDiscreteScheduler"/> with the scheduler config of FLUX.2-klein-4B, which shifts
    /// the schedule by the resolution: the sigmas of diffusers for each image size and step count.
    /// </summary>
    public class FlowMatchEulerDiscreteSchedulerTest {

        private static SchedulerConfig KleinConfig => new SchedulerConfig() {
            NumTrainTimesteps = 1000,
            Shift = 3.0f,
            UseDynamicShifting = true,
            TimeShiftType = "exponential",
        };

        [TestCase(1024, 4)]
        [TestCase(4096, 4)]
        [TestCase(4096, 28)]
        [TestCase(5000, 50)]
        public void Sigmas_MatchDiffusers(int imageSeqLen, int steps) {
            float mu = Flux2KleinPipeline.ComputeEmpiricalMu(imageSeqLen, steps);
            Assert.That(mu, Is.EqualTo(TestUtils.LoadFromFile($"flux2_klein_mu_{imageSeqLen}_{steps}")[0]).Within(1e-5f), "mu");

            using var scheduler = new FlowMatchEulerDiscreteScheduler(KleinConfig, BackendType.CPU);
            scheduler.SetTimesteps(ArrayUtils.Linspace(1f, 1f / steps, steps), mu);
            CollectionAssert.AreEqual(TestUtils.LoadFromFile($"flux2_klein_sigmas_{imageSeqLen}_{steps}"), scheduler.Sigmas, new FloatArrayComparer(1e-6f));
        }

        [Test]
        public void SetTimesteps_NeedsMuWithDynamicShifting() {
            using var scheduler = new FlowMatchEulerDiscreteScheduler(KleinConfig, BackendType.CPU);
            Assert.Throws<System.ArgumentException>(() => scheduler.SetTimesteps(4));
        }
    }
}
