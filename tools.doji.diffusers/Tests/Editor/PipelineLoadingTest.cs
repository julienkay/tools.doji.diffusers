using NUnit.Framework;
using System.Collections;
using System.IO;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine.TestTools;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Covers loading pipelines through AI Model Hub. Needs the models of the companion project's
    /// model-hub manifest to be downloaded (Window > AI Model Hub).
    /// </summary>
    public class PipelineLoadingTest {

        /// <summary>
        /// Verifies the async and the sync API load the same pipeline type, and conversions reuse components.
        /// </summary>
        [UnityTest]
        public IEnumerator FromPretrainedAsync_LoadsTheTinyPipeline() {
            Task<DiffusionPipeline> task = DiffusionPipeline.FromPretrainedAsync(TinyModels.SD, BackendType.CPU);
            while (!task.IsCompleted) {
                yield return null;
            }

            using DiffusionPipeline asyncPipeline = task.Result;
            using DiffusionPipeline syncPipeline = DiffusionPipeline.FromPretrained(TinyModels.SD, BackendType.CPU);

            Assert.That(asyncPipeline, Is.InstanceOf<StableDiffusionPipeline>());
            Assert.That(syncPipeline, Is.InstanceOf<StableDiffusionPipeline>());
            Assert.That(asyncPipeline.ModelId, Is.EqualTo(TinyModels.SD));

            using var img2img = (DiffusionPipeline)AutoPipelineForImage2Image.FromPipe(syncPipeline);
            Assert.That(img2img, Is.InstanceOf<StableDiffusionImg2ImgPipeline>());
            Assert.That(img2img.Unet, Is.SameAs(syncPipeline.Unet));
        }

        /// <summary>
        /// Verifies each part loads its .sentis file when the project has one, else its .onnx file.
        /// </summary>
        [TestCase(new[] { "unet/model.sentis" }, "unet/model.sentis")]
        [TestCase(new[] { "unet/model.onnx" }, "unet/model.onnx")]
        [TestCase(new[] { "unet/model.onnx", "unet/model.sentis" }, "unet/model.sentis")]
        public void GetModelPath_PrefersTheSentisFile(string[] files, string expected) {
            Assert.That(ModelRepository.GetModelPath("doji/model", "unet", path => System.Array.IndexOf(files, path) >= 0), Is.EqualTo(expected));
        }

        /// <summary>
        /// Verifies a part without a model file fails with a message that names both files.
        /// </summary>
        [Test]
        public void GetModelPath_NamesBothFilesWhenThePartHasNone() {
            var exception = Assert.Throws<FileNotFoundException>(() => ModelRepository.GetModelPath("doji/model", "unet", _ => false));
            Assert.That(exception.Message, Does.Contain("unet/model.sentis").And.Contain("unet/model.onnx").And.Contain("Window > AI Model Hub"));
        }

        /// <summary>
        /// Verifies a model no manifest declares fails, in batch mode, with a message that names the manifest entry to add.
        /// </summary>
        [Test]
        public void FromPretrained_ExplainsAModelThatNoManifestDeclares() {
            var exception = Assert.Throws<FileNotFoundException>(() => DiffusionPipeline.FromPretrained("doji/not-a-declared-model", BackendType.CPU));
            Assert.That(exception.Message, Does.Contain("\"id\": \"doji/not-a-declared-model\"").And.Contain("Window > AI Model Hub"));
        }

        private const string SdxlIndex = @"{
            ""_class_name"": ""StableDiffusionXLPipeline"", ""_diffusers_version"": ""0.30.0"",
            ""feature_extractor"": [null, null], ""safety_checker"": [""stable_diffusion"", ""StableDiffusionSafetyChecker""],
            ""scheduler"": [""diffusers"", ""EulerDiscreteScheduler""], ""text_encoder"": [""transformers"", ""CLIPTextModel""],
            ""text_encoder_2"": [""transformers"", ""CLIPTextModelWithProjection""], ""tokenizer"": [""transformers"", ""CLIPTokenizer""],
            ""tokenizer_2"": [""transformers"", ""CLIPTokenizer""], ""unet"": [""diffusers"", ""UNet2DConditionModel""],
            ""vae_decoder"": [""diffusers"", ""AutoencoderKL""], ""vae_encoder"": [""diffusers"", ""AutoencoderKL""] }";

        private static readonly string[] SdxlFiles = {
            "README.md", "model_index.json", "scheduler/scheduler_config.json",
            "safety_checker/config.json", "safety_checker/model.onnx",
            "text_encoder/config.json", "text_encoder/model.onnx", "text_encoder/model.sentis",
            "text_encoder_2/config.json", "text_encoder_2/model.onnx", "text_encoder_2/model.onnx_data",
            "tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json", "tokenizer/vocab.json",
            "tokenizer_2/merges.txt", "tokenizer_2/tokenizer_config.json", "tokenizer_2/vocab.json",
            "unet/config.json", "unet/model.onnx", "unet/model.onnx_data", "unet/diffusion_pytorch_model.safetensors",
            "vae_decoder/config.json", "vae_decoder/model.onnx", "vae_encoder/config.json", "vae_encoder/model.onnx",
        };

        /// <summary>
        /// Verifies the load prompt offers the files the loaders read: configs, tokenizers, and one model file per part,
        /// the .sentis file first. Not the safety checker, the PyTorch weights, or the VAE encoder of a txt2img load.
        /// </summary>
        [Test]
        public void PipelineFiles_SelectsTheFilesTheLoadReads() {
            var selected = PipelineFiles.Select(SdxlFiles, SdxlIndex, img2img: false, new string[0]);
            Assert.That(selected, Is.EquivalentTo(new[] {
                "model_index.json", "scheduler/scheduler_config.json",
                "text_encoder/config.json", "text_encoder/model.sentis",
                "text_encoder_2/config.json", "text_encoder_2/model.onnx",
                "tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json", "tokenizer/vocab.json",
                "tokenizer_2/merges.txt", "tokenizer_2/tokenizer_config.json", "tokenizer_2/vocab.json",
                "unet/config.json", "unet/model.onnx", "vae_decoder/config.json", "vae_decoder/model.onnx",
            }));
        }

        /// <summary>
        /// Verifies img2img adds the VAE encoder, and a part passed in from elsewhere downloads nothing.
        /// </summary>
        [Test]
        public void PipelineFiles_AddsTheVaeEncoderForImg2ImgAndSkipsPassedParts() {
            var selected = PipelineFiles.Select(SdxlFiles, SdxlIndex, img2img: true, new[] { "unet" });
            Assert.That(selected, Does.Contain("vae_encoder/model.onnx"));
            Assert.That(selected, Has.None.StartsWith("unet/"));
        }
    }
}
