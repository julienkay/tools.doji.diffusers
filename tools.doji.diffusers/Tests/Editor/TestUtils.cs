using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Diffusers.Editor.Tests {

    public static class TestUtils {

        /// <summary>
        /// Loads the given file into a float array.
        /// Expects comma-separated values in a text file in Resources.
        /// </summary>
        public static float[] LoadFromFile(string fileName) {
            TextAsset file = Resources.Load<TextAsset>(fileName);
            if (file == null) {
                throw new System.ArgumentException($"File '{fileName}' not found.");
            }
            string text = file.text;
            string[] stringValues = text.Split(',');

            float[] floatValues = new float[stringValues.Length];

            // Parse each string element into a float and store it in the float array
            for (int i = 0; i < stringValues.Length; i++) {
                string value = stringValues[i];
                if (float.TryParse(value, out float result)) {
                    floatValues[i] = result;
                } else {
                    // Handle parsing error if needed
                    Debug.LogError($"Error parsing value at index {i}: {value}");
                }
            }
            return floatValues;
        }

        /// <summary>
        /// Asserts two arrays are equal within a tolerance relative to max(1, |value|),
        /// and reports the largest difference when they are not.
        /// </summary>
        public static void AssertClose(float[] expected, float[] actual, float tolerance, string what) {
            NUnit.Framework.Assert.That(actual.Length, NUnit.Framework.Is.EqualTo(expected.Length), $"{what}: length");
            int worst = -1;
            float worstError = 0f;
            for (int i = 0; i < expected.Length; i++) {
                float error = System.Math.Abs(expected[i] - actual[i]) / System.Math.Max(1f, System.Math.Abs(expected[i]));
                if (!(error <= worstError)) {
                    worst = i;
                    worstError = error;
                }
            }
            NUnit.Framework.Assert.That(worstError <= tolerance, $"{what}: largest error {worstError} at index {worst} " +
                $"(expected {(worst >= 0 ? expected[worst] : 0)}, got {(worst >= 0 ? actual[worst] : 0)}), tolerance {tolerance}");
        }

        public static Tensor<float> LoadTensorFromFile(string fileName) {
            float[] data = LoadFromFile(fileName);
            return new Tensor<float>(new TensorShape(data.Length), data);
        }

        public static Tensor<float> LoadTensorFromFile(string fileName, TensorShape shape) {
            float[] data = LoadFromFile(fileName);
            return new Tensor<float>(shape, data);
        }

        /// <summary>
        /// Dumps a tensor to a png file.
        /// </summary>
        public static void ToFile(DiffusionPipeline sd, Tensor<float> generated) {
            var m = sd.GetMetadata();
            int width = m.Parameters.Width.Value;
            int height = m.Parameters.Height.Value;
            var tmp = RenderTexture.GetTemporary(width, height);
            TextureConverter.RenderToTexture(generated, tmp);
            PNGUtils.SaveToDisk(tmp, ".", m);
        }
    }
}