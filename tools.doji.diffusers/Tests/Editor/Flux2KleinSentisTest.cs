using Doji.AI.ModelHub;
using NUnit.Framework;
using System.Collections;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.TestTools;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Runs the usage example of the model card of a .sentis repository and compares the image with the one on the card.
    /// Explicit: it needs julienkay/FLUX.2-klein-4B-sentis-uint8 (6.6 GiB), an optional model of the companion
    /// project, enabled and downloaded in Window > AI Model Hub.
    /// </summary>
    [Explicit("Needs julienkay/FLUX.2-klein-4B-sentis-uint8 (6.6 GiB), enabled in Window > AI Model Hub.")]
    public class Flux2KleinSentisTest {

        private const string Model = "julienkay/FLUX.2-klein-4B-sentis-uint8";

        [UnityTest]
        public IEnumerator ModelCardExample_GivesTheImageOfTheCard() {
            Task<Texture2D> task = GenerateAsync();
            while (!task.IsCompleted) {
                yield return null;
            }
            Texture2D generated = task.Result;
            var expected = new Texture2D(2, 2);
            Assert.That(expected.LoadImage(Hub.ReadFile(Model, "images/fox.png")), Is.True);
            Assert.That((generated.width, generated.height), Is.EqualTo((expected.width, expected.height)));

            Color32[] a = generated.GetPixels32(), b = expected.GetPixels32();
            double difference = 0;
            for (int i = 0; i < a.Length; i++) {
                difference += Mathf.Abs(a[i].r - b[i].r) + Mathf.Abs(a[i].g - b[i].g) + Mathf.Abs(a[i].b - b[i].b);
            }
            difference /= a.Length * 3.0;
            Debug.Log($"Mean difference to the card image: {difference:F2} of 255");
            Assert.That(difference, Is.LessThan(2.0));
            Object.DestroyImmediate(generated);
            Object.DestroyImmediate(expected);
        }

        /// <summary>
        /// The usage example of the model card, then the image read back from the GPU.
        /// </summary>
        private static async Task<Texture2D> GenerateAsync() {
            using var pipeline = await Flux2KleinPipeline.FromPretrainedAsync(Model);
            using Tensor<float> image = await pipeline.GenerateAsync("A photo of a red fox sitting in a snowy forest, golden hour",
                width: 512, height: 512, numInferenceSteps: 4, guidanceScale: 1f, seed: 42);

            var target = RenderTexture.GetTemporary(512, 512, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            TextureConverter.RenderToTexture(image, target);
            var texture = new Texture2D(512, 512, TextureFormat.RGBA32, false);
            RenderTexture previous = RenderTexture.active;
            RenderTexture.active = target;
            texture.ReadPixels(new Rect(0, 0, 512, 512), 0, 0);
            texture.Apply();
            RenderTexture.active = previous;
            RenderTexture.ReleaseTemporary(target);
            return texture;
        }
    }
}
