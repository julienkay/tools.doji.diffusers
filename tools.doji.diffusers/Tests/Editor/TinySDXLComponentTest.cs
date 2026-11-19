using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Compares the parts of the tiny SDXL pipeline with diffusers' StableDiffusionXLPipeline:
    /// the scheduler setup and the prompt encoding with both text encoders.
    /// </summary>
    public class TinySDXLComponentTest {

        private DiffusionPipeline _pipeline;

        [OneTimeSetUp]
        public void SetUp() {
            _pipeline = DiffusionPipeline.FromPretrained(TinyModels.SDXL);
        }

        [OneTimeTearDown]
        public void TearDown() {
            _pipeline?.Dispose();
        }

        [Test]
        public void Scheduler_MatchesDiffusers() {
            var scheduler = (EulerScheduler)_pipeline.Scheduler;
            scheduler.SetTimesteps(2);
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_timesteps"), scheduler.GetTimesteps(), 1e-5f, "timesteps");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_sigmas"), scheduler.Sigmas, 1e-5f, "sigmas");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_init_noise_sigma"), new[] { scheduler.InitNoiseSigma }, 1e-5f, "init noise sigma");
        }

        [Test]
        public void EncodePrompt_MatchesDiffusers() {
            // Generate sets the batch size that EncodePrompt reads.
            _pipeline.Generate(new Parameters() { Prompt = TinyModels.Prompt, NumInferenceSteps = 1, Width = 64, Height = 64 });
            var embeddings = _pipeline.EncodePrompt(TinyModels.Prompt, 1, true);
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_prompt_embeds"), embeddings.PromptEmbeds.DownloadToArray(), 1e-4f, "prompt embeddings");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_sdxl_pooled_prompt_embeds"), embeddings.PooledPromptEmbeds.DownloadToArray(), 1e-4f, "pooled prompt embeddings");
        }
    }
}
