using Doji.AI.Transformers;
using NUnit.Framework;
using System.Linq;
using Unity.InferenceEngine;
using static Doji.AI.Diffusers.DiffusionPipeline;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Runs each component of a tiny pipeline and compares it with onnxruntime on the same ONNX file.
    /// The reference data comes from tools/tiny_pipelines/make_tiny_pipelines.py.
    /// </summary>
    public abstract class TinyComponentTest {

        protected abstract string Prefix { get; }
        protected abstract DiffusionModel Model { get; }
        protected abstract TensorShape LatentsShape { get; }

        /// <summary>The first timestep of the 2-step schedule of the pipeline test.</summary>
        private int Timestep => (int)TestUtils.LoadFromFile($"{Prefix}_timestep")[0];

        private const BackendType Backend = BackendType.GPUCompute;

        private int[] EncodePrompt() {
            ClipTokenizer tokenizer = PretrainedFiles.Complete(LoadTokenizerAsync(PretrainedFiles.Open(Model)));
            return tokenizer.Encode(
                TinyModels.Prompt,
                padding: Padding.MaxLength,
                maxLength: tokenizer.ModelMaxLength,
                truncation: Truncation.LongestFirst
            ).InputIds.ToArray();
        }

        private Tensor<float> Latents() {
            return TestUtils.LoadTensorFromFile($"{Prefix}_latents", LatentsShape);
        }

        [Test]
        public void Tokenizer_MatchesTransformers() {
            int[] expected = TestUtils.LoadFromFile($"{Prefix}_input_ids").Select(v => (int)v).ToArray();
            CollectionAssert.AreEqual(expected, EncodePrompt());
        }

        [Test]
        public void TextEncoder_MatchesOnnxRuntime() {
            int[] ids = EncodePrompt();
            using Tensor<int> tokens = new Tensor<int>(new TensorShape(1, ids.Length), ids);
            using TextEncoder textEncoder = new TextEncoder(LoadTextEncoder(Model), null, Backend);
            var output = textEncoder.Execute(tokens)[0] as Tensor<float>;
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_prompt_embeds"), output.DownloadToArray(), 1e-4f, "prompt embeddings");
        }

        [Test]
        public void Unet_MatchesOnnxRuntime() {
            float[] embeds = TestUtils.LoadFromFile($"{Prefix}_prompt_embeds");
            using Unet unet = PretrainedFiles.Complete(Unet.FromPretrainedAsync(PretrainedFiles.Open(Model), Backend));
            using Tensor<float> latents = Latents();
            using Tensor<float> promptEmbeds = new Tensor<float>(new TensorShape(1, 77, embeds.Length / 77), embeds);
            using Tensor timestep = unet.CreateTimestep(new TensorShape(1), Timestep);
            Tensor<float> output = unet.Execute(latents, timestep, promptEmbeds);
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_unet_output"), output.DownloadToArray(), 1e-3f, "unet output");
        }

        [Test]
        public void Unet_RejectsADisposedInput() {
            float[] embeds = TestUtils.LoadFromFile($"{Prefix}_prompt_embeds");
            using Unet unet = PretrainedFiles.Complete(Unet.FromPretrainedAsync(PretrainedFiles.Open(Model), Backend));
            Tensor<float> latents = Latents();
            latents.Dispose();
            using Tensor<float> promptEmbeds = new Tensor<float>(new TensorShape(1, 77, embeds.Length / 77), embeds);
            using Tensor timestep = unet.CreateTimestep(new TensorShape(1), Timestep);
            Assert.Throws<System.ObjectDisposedException>(() => unet.Execute(latents, timestep, promptEmbeds));
        }

        [Test]
        public void VaeDecoder_MatchesOnnxRuntime() {
            using VaeDecoder decoder = PretrainedFiles.Complete(VaeDecoder.FromPretrainedAsync(PretrainedFiles.Open(Model), Backend));
            using Tensor<float> latents = Latents();
            Tensor<float> output = decoder.Execute(latents);
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_vae_decoder_output"), output.DownloadToArray(), 1e-3f, "vae decoder output");
        }

        /// <summary>
        /// The encoder gets the input image of the official img2img fast tests, normalized to [-1, 1].
        /// Its latent is the mean of the latent distribution.
        /// </summary>
        [Test]
        public void VaeEncoder_MatchesOnnxRuntime() {
            float[] image = TestUtils.LoadFromFile($"{Prefix}_img2img_image").Select(v => v * 2f - 1f).ToArray();
            using VaeEncoder encoder = PretrainedFiles.Complete(VaeEncoder.FromPretrainedAsync(PretrainedFiles.Open(Model), Backend));
            using Tensor<float> sample = new Tensor<float>(new TensorShape(1, 3, 32, 32), image);
            Tensor<float> output = encoder.Execute(sample);
            TestUtils.AssertClose(TestUtils.LoadFromFile($"{Prefix}_vae_encoder_output"), output.DownloadToArray(), 1e-3f, "vae encoder output");
        }
    }

    public class TinyComponentTestSD : TinyComponentTest {
        protected override string Prefix => "tiny_sd";
        protected override DiffusionModel Model => TinyModels.SD;
        protected override TensorShape LatentsShape => new TensorShape(1, 4, 32, 32);
    }

    public class TinyComponentTestSD2 : TinyComponentTest {
        protected override string Prefix => "tiny_sd2";
        protected override DiffusionModel Model => TinyModels.SD2;
        protected override TensorShape LatentsShape => new TensorShape(1, 4, 32, 32);
    }
}
