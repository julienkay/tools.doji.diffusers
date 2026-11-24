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

            var img2img = (DiffusionPipeline)syncPipeline.As<IImg2ImgPipeline>();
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
        /// Verifies a model no manifest declares fails with a message that names the fix.
        /// </summary>
        [Test]
        public void FromPretrained_ExplainsAModelThatNoManifestDeclares() {
            var exception = Assert.Throws<FileNotFoundException>(() => DiffusionPipeline.FromPretrained("doji/not-a-declared-model", BackendType.CPU));
            Assert.That(exception.Message, Does.Contain("model-hub-manifest.json").And.Contain("Window > AI Model Hub"));
        }
    }
}
