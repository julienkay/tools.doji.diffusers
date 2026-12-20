using NUnit.Framework;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// The FLUX.2 transformer and text encoder from GGUF files against diffusers and transformers: the transformer of
    /// the tiny FLUX.2 [klein] pipeline with the tensor names of Black Forest Labs, and a tiny random Qwen3 model with
    /// the tensor names of llama.cpp. The files (TinyModels.Flux2KleinGguf) and the reference data come from tools/tiny_pipelines/make_tiny_gguf.py.
    /// </summary>
    public class TinyFlux2GgufTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private static readonly int[] QwenOutLayers = { 1, 3 };

        private bool _integerDotProducts;

        /// <summary>
        /// The reference data has float inputs, so the tests run the float kernels of BlockQuant.MatMul. From 17 rows
        /// of input, the integer kernels of Direct3D 12 and Vulkan round the input to int8, as llama.cpp does.
        /// </summary>
        [SetUp]
        public void UseFloatKernels() {
            _integerDotProducts = BlockQuant.IntegerDotProducts;
            BlockQuant.IntegerDotProducts = false;
        }

        [TearDown]
        public void RestoreKernels() => BlockQuant.IntegerDotProducts = _integerDotProducts;

        private static int[] Ints(string name) => TestUtils.LoadFromFile(name).Select(v => (int)v).ToArray();

        [Test]
        public void Transformer_TakesItsConfigFromTheTensorShapes() {
            using var transformer = Flux2Transformer.FromSingleFile(TinyModels.Flux2KleinGguf, "tiny_flux2_transformer.gguf", Backend);
            Assert.That(transformer.Config.InChannels, Is.EqualTo(4));
            Assert.That(transformer.Config.JointAttentionDim, Is.EqualTo(16));
        }

        [Test]
        /// <summary>
        /// The F32 file, and the Q8_0 file against diffusers with the values the Q8_0 file holds.
        /// </summary>
        [TestCase("tiny_flux2_transformer.gguf", "tiny_flux2_transformer_output")]
        [TestCase("tiny_flux2_transformer_q8_0.gguf", "tiny_flux2_gguf_q8_0_transformer_output")]
        public void Transformer_MatchesDiffusers(string file, string expected) {
            using var transformer = Flux2Transformer.FromSingleFile(TinyModels.Flux2KleinGguf, file, Backend);
            TestUtils.AssertClose(TestUtils.LoadFromFile(expected), TinyFlux2Test.RunTransformer(transformer), 1e-4f, "transformer output");
        }

        [TestCase("tiny_qwen3_text_encoder.gguf", "tiny_qwen3_gguf_prompt_embeds")]
        [TestCase("tiny_qwen3_text_encoder_q8_0.gguf", "tiny_qwen3_gguf_q8_0_prompt_embeds")]
        public void TextEncoder_MatchesTransformers(string file, string expected) {
            using var textEncoder = TextEncoder.FromSingleFile(TinyModels.Flux2KleinGguf, file, Backend);
            textEncoder.SetOutLayers(QwenOutLayers);
            TestUtils.AssertClose(TestUtils.LoadFromFile(expected), Encode(textEncoder), 1e-4f, "prompt embeddings");
        }

        /// <summary>
        /// The Q8_0 files with the integer kernels, the default on Direct3D 12 and Vulkan. The tolerance is for the
        /// int8 rounding of the input: this only checks that the default path works. BlockQuantTest of sentis-utils
        /// checks the values of the kernels.
        /// </summary>
        [Test]
        public void Q8_0_WithIntegerDotProducts_IsCloseToTheReference() {
            if (SystemInfo.graphicsDeviceType is not (GraphicsDeviceType.Direct3D12 or GraphicsDeviceType.Vulkan)) {
                Assert.Ignore($"No integer kernels on {SystemInfo.graphicsDeviceType}.");
            }
            using var transformer = Flux2Transformer.FromSingleFile(TinyModels.Flux2KleinGguf, "tiny_flux2_transformer_q8_0.gguf", Backend);
            using var textEncoder = TextEncoder.FromSingleFile(TinyModels.Flux2KleinGguf, "tiny_qwen3_text_encoder_q8_0.gguf", Backend);
            textEncoder.SetOutLayers(QwenOutLayers);
            float[] floatLatents = TinyFlux2Test.RunTransformer(transformer), floatEmbeds = Encode(textEncoder);

            BlockQuant.IntegerDotProducts = true;
            float[] latents = TinyFlux2Test.RunTransformer(transformer), embeds = Encode(textEncoder);

            Assert.That(latents, Is.Not.EqualTo(floatLatents), "the transformer did not run the integer kernels");
            Assert.That(embeds, Is.Not.EqualTo(floatEmbeds), "the text encoder did not run the integer kernels");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_flux2_gguf_q8_0_transformer_output"), latents, 1e-2f, "transformer output");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_qwen3_gguf_q8_0_prompt_embeds"), embeds, 1e-2f, "prompt embeddings");
        }

        private static float[] Encode(TextEncoder textEncoder) {
            int[] ids = Ints("tiny_qwen3_gguf_input_ids");
            using var inputIds = new Tensor<int>(new TensorShape(1, ids.Length), ids);
            using var mask = new Tensor<int>(new TensorShape(1, ids.Length), Ints("tiny_qwen3_gguf_attention_mask"));
            var output = SyncTask.Run(textEncoder.ExecuteAsync(inputIds, mask, sync: true))[0] as Tensor<float>;
            return output.DownloadToArray();
        }

        /// <summary>
        /// The pipeline builds a GGUF text encoder for the <c>text_encoder_out_layers</c> of its config: layer 1 of
        /// the tiny pipeline, so one hidden state of 32 values per token.
        /// </summary>
        [Test]
        public void Pipeline_BuildsTheGgufTextEncoderForItsLayers() {
            var textEncoder = TextEncoder.FromSingleFile(TinyModels.Flux2KleinGguf, "tiny_qwen3_text_encoder.gguf", Backend);
            using var pipeline = Flux2KleinPipeline.FromPretrained(TinyModels.Flux2Klein, Backend, textEncoder: textEncoder);
            Assert.That(pipeline.TextEncoder, Is.SameAs(textEncoder));
            Assert.That(Encode(textEncoder).Length, Is.EqualTo(Ints("tiny_qwen3_gguf_input_ids").Length * 32));
        }

        [Test]
        public void TextEncoder_WithoutItsPipeline_Throws() {
            using var textEncoder = TextEncoder.FromSingleFile(TinyModels.Flux2KleinGguf, "tiny_qwen3_text_encoder.gguf", Backend);
            Assert.Throws<System.InvalidOperationException>(() => Encode(textEncoder));
        }

        /// <summary>
        /// The pipeline with the GGUF transformer in place of the one of the repository gives the image of diffusers.
        /// </summary>
        [Test]
        public void Pipeline_WithTheGgufTransformer_MatchesDiffusers() {
            var transformer = Flux2Transformer.FromSingleFile(TinyModels.Flux2KleinGguf, "tiny_flux2_transformer.gguf", Backend);
            using var pipeline = Flux2KleinPipeline.FromPretrained(TinyModels.Flux2Klein, Backend, transformer: transformer);
            Assert.That(pipeline.Transformer, Is.SameAs(transformer));
            var steps = new List<float[]>();
            using Tensor<float> latents = TestUtils.LoadTensorFromFile("tiny_flux2_latents", new TensorShape(1, 4, 16, 16));
            using var output = pipeline.Generate(new Text2ImageParameters() {
                Prompt = TinyModels.Prompt,
                Width = 32,
                Height = 32,
                NumInferenceSteps = 2,
                GuidanceScale = 4f,
                Latents = latents,
                Callback = (step, timestep, stepLatents) => steps.Add(stepLatents.DownloadToArray()),
            });
            for (int i = 0; i < steps.Count; i++) {
                TestUtils.AssertClose(TestUtils.LoadFromFile($"tiny_flux2_step_{i}"), steps[i], 1e-3f, $"latents after step {i}");
            }
            Assert.That(output.Images.DownloadToArray().Any(float.IsNaN), Is.False);
        }
    }
}
