using NUnit.Framework;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// The FLUX.3 transformer and text encoder from GGUF files against diffusers and transformers: a tiny random
    /// Flux3Transformer2DModel with the tensor names of Black Forest Labs, and a tiny random Qwen3-VL language model with
    /// the tensor names of llama.cpp. The files and the reference data come from
    /// tools/tiny_pipelines/make_tiny_flux3_gguf.py, and
    /// the files are in julienkay/tiny-flux3-klein-pipe-gguf.
    /// </summary>
    public class TinyFlux3GgufTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private static readonly int[] QwenOutLayers = { 1, 2 };

        private static int[] Ints(string name) => TestUtils.LoadFromFile(name).Select(v => (int)v).ToArray();

        [Test]
        public void Transformer_TakesItsConfigFromTheTensorShapes() {
            using var transformer = Flux3Transformer.FromSingleFile(TinyModels.Flux3KleinGguf, "tiny_flux3_transformer.gguf", Backend);
            Assert.That(transformer.Config.InChannels, Is.EqualTo(8));
            Assert.That(transformer.Config.JointAttentionDim, Is.EqualTo(64));
            Assert.That(transformer.Config.FlowMap, Is.True);
        }

        [Test]
        public void Flux2Transformer_RejectsAFlux3File() {
            var e = Assert.Throws<System.ArgumentException>(() => Flux2Transformer.FromSingleFile(TinyModels.Flux3KleinGguf, "tiny_flux3_transformer.gguf", Backend));
            StringAssert.Contains(nameof(Flux3Transformer), e.Message);
        }

        /// <summary>
        /// The F32 file, and the Q8_0 file against diffusers with the values the Q8_0 file holds.
        /// </summary>
        [TestCase("tiny_flux3_transformer.gguf", "tiny_flux3_gguf_transformer_output")]
        [TestCase("tiny_flux3_transformer_q8_0.gguf", "tiny_flux3_gguf_q8_0_transformer_output")]
        public void Transformer_MatchesDiffusers(string file, string expected) {
            using var transformer = Flux3Transformer.FromSingleFile(TinyModels.Flux3KleinGguf, file, Backend);
            using var hidden = TestUtils.LoadTensorFromFile("tiny_flux3_gguf_hidden_states", new TensorShape(1, 16, 8));
            using var encoder = TestUtils.LoadTensorFromFile("tiny_flux3_gguf_encoder_hidden_states", new TensorShape(1, 12, 64));
            using var imgIds = TestUtils.LoadTensorFromFile("tiny_flux3_gguf_img_ids", new TensorShape(1, 16, 4));
            using var txtIds = TestUtils.LoadTensorFromFile("tiny_flux3_gguf_txt_ids", new TensorShape(1, 12, 4));
            using var timestep = new Tensor<float>(new TensorShape(1), new[] { 0.7f });
            using var target = new Tensor<float>(new TensorShape(1), new[] { 0.4f });
            var output = SyncTask.Run(transformer.ExecuteAsync(hidden, encoder, timestep, target, imgIds, txtIds, sync: true));
            TestUtils.AssertClose(TestUtils.LoadFromFile(expected), output.DownloadToArray(), 1e-4f, "transformer output");
        }

        [TestCase("tiny_qwen3vl_text_encoder.gguf", "tiny_qwen3vl_gguf_prompt_embeds")]
        [TestCase("tiny_qwen3vl_text_encoder_q8_0.gguf", "tiny_qwen3vl_gguf_q8_0_prompt_embeds")]
        public void TextEncoder_MatchesTransformers(string file, string expected) {
            using var textEncoder = TextEncoder.FromSingleFile(TinyModels.Flux3KleinGguf, file, Backend);
            textEncoder.SetOutLayers(QwenOutLayers);
            int[] ids = Ints("tiny_qwen3vl_gguf_input_ids");
            var shape = new TensorShape(1, ids.Length);
            using var inputIds = new Tensor<int>(shape, ids);
            using var mask = new Tensor<int>(shape, Ints("tiny_qwen3vl_gguf_attention_mask"));
            using var positions = new Tensor<int>(shape, Ints("tiny_qwen3vl_gguf_position_ids"));
            var output = SyncTask.Run(textEncoder.ExecuteAsync(inputIds, mask, positions, sync: true))[0] as Tensor<float>;
            TestUtils.AssertClose(TestUtils.LoadFromFile(expected), output.DownloadToArray(), 1e-4f, "prompt embeddings");
        }

        /// <summary>
        /// The VAE decoder from a .safetensors file with the tensor names of diffusers and of Black Forest Labs.
        /// </summary>
        [TestCase("tiny_flux3_vae.safetensors")]
        [TestCase("tiny_flux3_ae.safetensors")]
        public void VaeDecoder_FromSafetensors_MatchesDiffusers(string file) {
            using var vae = VaeDecoder.FromSingleFile(TinyModels.Flux3KleinGguf, file, Backend);
            Assert.That(vae.Config.LatentChannels, Is.EqualTo(2));
            using var latents = TestUtils.LoadTensorFromFile("tiny_flux3_vae_latents", new TensorShape(1, 8, 3, 5));
            var image = SyncTask.Run(vae.ExecuteAsync(latents, sync: true));
            Assert.That(image.shape, Is.EqualTo(new TensorShape(1, 3, 12, 20)));
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_flux3_vae_image"), image.DownloadToArray(), 1e-4f, "image");
        }

        /// <summary>
        /// The whole pipeline against diffusers' Flux3DistilledModularPipeline, with the Qwen3 tokenizer of the tiny
        /// FLUX.2 pipeline.
        /// </summary>
        [Test]
        public void Pipeline_MatchesDiffusers() {
            using var flux2 = Flux2KleinPipeline.FromPretrained(TinyModels.Flux2Klein, Backend);
            using var pipeline = new Flux3KleinPipeline(
                Flux3Transformer.FromSingleFile(TinyModels.Flux3KleinGguf, "tiny_flux3_transformer.gguf", Backend),
                TextEncoder.FromSingleFile(TinyModels.Flux3KleinGguf, "tiny_qwen3vl_text_encoder.gguf", Backend),
                VaeDecoder.FromSingleFile(TinyModels.Flux3KleinGguf, "tiny_flux3_ae.safetensors", Backend),
                flux2.Tokenizer, Backend, QwenOutLayers);
            var (ids, _, _) = pipeline.Tokenize(TinyModels.Prompt);
            CollectionAssert.AreEqual(Ints("tiny_flux3_pipeline_input_ids"), ids, "token ids");

            var steps = new List<float[]>();
            using var latents = TestUtils.LoadTensorFromFile("tiny_flux3_pipeline_latents", new TensorShape(1, 8, 4, 4));
            using var output = pipeline.Generate(new Text2ImageParameters() {
                Prompt = TinyModels.Prompt,
                Width = 16,
                Height = 16,
                NumInferenceSteps = 3,
                Latents = latents,
                Callback = (step, timestep, stepLatents) => steps.Add(stepLatents.DownloadToArray()),
            });
            Assert.That(steps.Count, Is.EqualTo(3));
            for (int i = 0; i < steps.Count; i++) {
                TestUtils.AssertClose(TestUtils.LoadFromFile($"tiny_flux3_pipeline_step_{i}"), steps[i], 1e-3f, $"latents after step {i}");
            }
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_flux3_pipeline_image"), output.Images.DownloadToArray(), 1e-3f, "image");
        }
    }
}
