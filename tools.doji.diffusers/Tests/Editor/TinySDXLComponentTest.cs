using Doji.AI.Transformers;
using NUnit.Framework;
using System.Collections.Generic;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Compares the parts of the tiny SDXL pipeline with diffusers' StableDiffusionXLPipeline:
    /// the scheduler setup and the prompt encoding with both text encoders.
    /// </summary>
    public class TinySDXLComponentTest {

        private StableDiffusionXLPipeline _pipeline;

        [OneTimeSetUp]
        public void SetUp() {
            _pipeline = StableDiffusionXLPipeline.FromPretrained(TinyModels.SDXL);
        }

        [OneTimeTearDown]
        public void TearDown() {
            _pipeline?.Dispose();
        }

        [Test]
        public void Scheduler_MatchesDiffusers() {
            var scheduler = (EulerScheduler)_pipeline.Scheduler;
            scheduler.SetTimesteps(2);
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_timesteps"), scheduler.Timesteps, 1e-5f, "timesteps");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_sigmas"), scheduler.Sigmas, 1e-5f, "sigmas");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_init_noise_sigma"), new[] { scheduler.InitNoiseSigma }, 1e-5f, "init noise sigma");
        }

        [Test]
        public void EncodePrompt_MatchesDiffusers() {
            var embeddings = _pipeline.EncodePrompt(TinyModels.Prompt, 1, true);
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_prompt_embeds"), embeddings.PromptEmbeds.DownloadToArray(), 1e-4f, "prompt embeddings");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_pooled_prompt_embeds"), embeddings.PooledPromptEmbeds.DownloadToArray(), 1e-4f, "pooled prompt embeddings");
        }

        [Test]
        public void EncodePrompt_WithANegativePrompt_MatchesDiffusers() {
            var embeddings = _pipeline.EncodePrompt(TinyModels.Prompt, 1, true, negativePrompt: "blurry");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_negative_prompt_embeds"), embeddings.NegativePromptEmbeds.DownloadToArray(), 1e-4f, "negative prompt embeddings");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_negative_pooled_prompt_embeds"), embeddings.NegativePooledPromptEmbeds.DownloadToArray(), 1e-4f, "negative pooled prompt embeddings");
        }

        [Test]
        public void EncodePrompt_WithoutAPrompt_TakesTheBatchSizeFromThePromptEmbeddings() {
            var encoded = _pipeline.EncodePrompt(TinyModels.Prompt, 1, true);
            var embeddings = _pipeline.EncodePrompt(null, 1, true,
                promptEmbeds: encoded.PromptEmbeds, pooledPromptEmbeds: encoded.PooledPromptEmbeds);
            Assert.That(embeddings.NegativePromptEmbeds.shape, Is.EqualTo(encoded.NegativePromptEmbeds.shape));
            TestUtils.AssertClose(encoded.NegativePromptEmbeds.DownloadToArray(), embeddings.NegativePromptEmbeds.DownloadToArray(), 1e-5f, "negative prompt embeddings");
        }

        [Test]
        public void Generate_RejectsABatchOfPrompts() {
            BatchInput prompts = new BatchInput(new List<string>() { TinyModels.Prompt, "a cat" });
            Assert.Throws<System.ArgumentException>(() => _pipeline.Generate(new StableDiffusionXLParameters() { Prompt = prompts, NumInferenceSteps = 1, Width = 64, Height = 64 }));
        }
    }
}
