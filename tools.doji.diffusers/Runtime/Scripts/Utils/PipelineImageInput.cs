using System;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// An image that a pipeline takes, like diffusers' <c>PipelineImageInput</c>: a <see cref="Texture"/> or a
    /// tensor of shape (batch, channels, height, width) in [0, 1]. Both convert to it implicitly.
    /// </summary>
    /// <remarks>
    /// A texture is read as sRGB bytes in linear and in gamma projects, so a pipeline sees the pixel values of the
    /// image file. The pipeline reads it on the main thread when the run starts.
    /// </remarks>
    public sealed class PipelineImageInput {

        /// <summary>The image as a tensor, or null.</summary>
        public Tensor<float> Tensor { get; }

        /// <summary>The image as a texture, or null.</summary>
        public Texture Texture { get; }

        public PipelineImageInput(Tensor<float> tensor) {
            Tensor = tensor ?? throw new ArgumentNullException(nameof(tensor));
        }

        public PipelineImageInput(Texture texture) {
            Texture = texture != null ? texture : throw new ArgumentNullException(nameof(texture));
        }

        public static implicit operator PipelineImageInput(Tensor<float> tensor) => tensor == null ? null : new PipelineImageInput(tensor);

        public static implicit operator PipelineImageInput(Texture texture) => texture == null ? null : new PipelineImageInput(texture);

        /// <summary>
        /// The image as a tensor: the tensor input, or the texture read into a tensor that <paramref name="ops"/> owns.
        /// </summary>
        internal Tensor<float> ToTensor(Ops ops) {
            if (Tensor != null) {
                return Tensor;
            }
            Tensor<float> tensor = FromTexture(Texture);
            ops.WaveOwnership(tensor);
            return tensor;
        }

        /// <summary>
        /// The RGB channels of <paramref name="texture"/>, top row first.
        /// </summary>
        private static Tensor<float> FromTexture(Texture texture) {
            int width = texture.width, height = texture.height;
            // A blit to an sRGB target keeps the bytes of an sRGB texture, whatever the color space.
            var target = RenderTexture.GetTemporary(width, height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            var readable = new Texture2D(width, height, TextureFormat.RGBA32, mipChain: false, linear: false);
            RenderTexture active = RenderTexture.active;
            try {
                Graphics.Blit(texture, target);
                RenderTexture.active = target;
                readable.ReadPixels(new Rect(0, 0, width, height), 0, 0, recalculateMipMaps: false);
                Color32[] pixels = readable.GetPixels32();
                var data = new float[3 * height * width];
                int plane = height * width;
                for (int y = 0; y < height; y++) {
                    // Texture rows start at the bottom.
                    int row = (height - 1 - y) * width;
                    for (int x = 0; x < width; x++) {
                        Color32 c = pixels[row + x];
                        int i = y * width + x;
                        data[i] = c.r / 255f;
                        data[plane + i] = c.g / 255f;
                        data[2 * plane + i] = c.b / 255f;
                    }
                }
                return new Tensor<float>(new TensorShape(1, 3, height, width), data);
            } finally {
                RenderTexture.active = active;
                RenderTexture.ReleaseTemporary(target);
                UnityEngine.Object.DestroyImmediate(readable);
            }
        }
    }
}
