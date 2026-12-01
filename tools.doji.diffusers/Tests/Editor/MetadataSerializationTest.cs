using NUnit.Framework;
using System.Text;

namespace Doji.AI.Diffusers.Editor.Tests {

    public class MetadataSerializationTest {

        [Test]
        public void Metadata_RoundTripsWithTheParametersClassOfThePipeline() {
            Metadata metadata = new Metadata() {
                Model = "TestModel",
                Pipeline = nameof(StableDiffusionXLPipeline),
                Scheduler = "TestScheduler",
                Parameters = new StableDiffusionXLParameters {
                    Prompt = "TestPrompt",
                    Seed = 3,
                    OriginalSize = (1024, 768),
                    Latents = new Unity.InferenceEngine.Tensor<float>(new Unity.InferenceEngine.TensorShape(1)),
                }
            };
            string serialized = metadata.Serialize();
            metadata.Parameters.Latents.Dispose();

            Assert.That(serialized, Does.Contain($"\"package_version\":\"{Metadata.CurrentPackageVersion}\""));
            Assert.That(serialized, Does.Not.Contain("latents"));
            Assert.That(serialized, Does.Contain("\"prompt\":\"TestPrompt\""), "the prompt as diffusers writes it");

            Metadata deserialized = Metadata.Deserialize(serialized);
            Assert.That(deserialized.Comment, Is.Not.Null);
            Assert.That(deserialized.Scheduler, Is.EqualTo("TestScheduler"));
            var parameters = (StableDiffusionXLParameters)deserialized.Parameters;
            Assert.That(parameters.Prompt.ToString(), Is.EqualTo("TestPrompt"));
            Assert.That(parameters.Seed, Is.EqualTo(3));
            Assert.That(parameters.OriginalSize, Is.EqualTo((1024, 768)));
        }

        [Test]
        public void CurrentPackageVersion_ComesFromTheAssembly() {
            Assert.That(Metadata.CurrentPackageVersion, Does.Match(@"^\d+\.\d+\.\d+"));
        }

        [Test]
        public void Deserialize_KeepsTheVersionOfTheFile() {
            string json = "{\"comment\":\"c\",\"package_version\":\"0.1.0\",\"model\":\"TestModel\",\"pipeline\":\"TestPipeline\",\"sampler\":\"TestSampler\",\"parameters\":{\"prompt\":\"p\"}}";
            Metadata deserialized = Metadata.Deserialize(json);
            Assert.That(deserialized.PackageVersion, Is.EqualTo("0.1.0"));
            Assert.That(deserialized.Parameters, Is.TypeOf<Text2ImageParameters>());
            Assert.That(((Text2ImageParameters)deserialized.Parameters).Prompt.ToString(), Is.EqualTo("p"));
        }

        [Test]
        public void Deserialize_ReadsTheTypedPromptsOfOlderFiles() {
            string json = "{\"pipeline\":\"StableDiffusionPipeline\",\"parameters\":{\"prompt\":{\"Type\":\"SingleInput\",\"Value\":\"p\"},\"negative_prompt\":[\"a\",\"b\"]}}";
            var parameters = (Text2ImageParameters)Metadata.Deserialize(json).Parameters;
            Assert.That(parameters.Prompt.ToString(), Is.EqualTo("p"));
            Assert.That(parameters.NegativePrompt, Is.EqualTo((PromptInput)new[] { "a", "b" }));
        }

        [Test]
        public void Metadata_WritesABatchOfPromptsAsAnArray() {
            var metadata = new Metadata() {
                Pipeline = nameof(StableDiffusionPipeline),
                Parameters = new Text2ImageParameters { Prompt = new[] { "a", "b" } },
            };
            string serialized = metadata.Serialize();
            Assert.That(serialized, Does.Contain("\"prompt\":[\"a\",\"b\"]"));
            Assert.That(serialized, Does.Not.Contain("negative_prompt"));
            var parameters = (Text2ImageParameters)Metadata.Deserialize(serialized).Parameters;
            Assert.That(parameters.Prompt.Count, Is.EqualTo(2));
            Assert.That(parameters.Prompt[1], Is.EqualTo("b"));
            Assert.That(parameters.NegativePrompt.IsEmpty, Is.True);
        }

        [Test]
        public void PngMetadata_ReadsTheTextAddText() {
            byte[] png = UnityEngine.ImageConversion.EncodeArrayToPNG(new byte[4 * 4], UnityEngine.Experimental.Rendering.GraphicsFormat.R8G8B8A8_UNorm, 2, 2);
            string text = "{\"model\":\"m\",\"comment\":\"ü\"}";
            byte[] withText = PngMetadata.AddText(png, PngMetadata.Keyword, text);

            Assert.That(PngMetadata.ReadText(withText, PngMetadata.Keyword), Is.EqualTo(text));
            Assert.That(PngMetadata.ReadText(png, PngMetadata.Keyword), Is.Null);
            Assert.That(PngMetadata.Read(withText).Model, Is.EqualTo("m"));

            var texture = new UnityEngine.Texture2D(1, 1);
            try {
                Assert.That(UnityEngine.ImageConversion.LoadImage(texture, withText), Is.True, "Unity reads the PNG file");
                Assert.That(texture.width, Is.EqualTo(2));
            } finally {
                UnityEngine.Object.DestroyImmediate(texture);
            }
        }

        [Test]
        public void PngMetadata_RejectsAFileThatIsNotPng() {
            Assert.Throws<System.ArgumentException>(() => PngMetadata.Read(Encoding.ASCII.GetBytes("not a png file, but long enough")));
        }
    }
}
