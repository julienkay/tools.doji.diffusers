using System;
using System.IO;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Experimental.Rendering;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The result of a pipeline run. It owns its tensors: dispose it when done.
    /// </summary>
    public abstract class PipelineOutput : IDisposable {

        /// <summary>What made this output, with the seed and the defaults of the pipeline filled in.</summary>
        public Metadata Metadata { get; }

        /// <summary>The images that <see cref="ToTexture"/> and <see cref="SaveAsPng"/> convert, (batch, 1 or 3, height, width) in [0, 1].</summary>
        protected abstract Tensor<float> ImageTensor { get; }

        private float[] _pixels;
        private float[] Pixels => _pixels ??= ImageTensor.DownloadToArray();

        /// <summary>The number of images.</summary>
        public int Count => ImageTensor.shape[0];

        protected PipelineOutput(Metadata metadata) {
            Metadata = metadata;
        }

        /// <summary>
        /// Image <paramref name="index"/> as a new sRGB <see cref="TextureFormat.RGBA32"/> texture with the bytes of the
        /// image. The caller destroys it.
        /// </summary>
        public Texture2D ToTexture(int index = 0) {
            var (width, height) = Size;
            var texture = new Texture2D(width, height, TextureFormat.RGBA32, mipChain: false, linear: false);
            texture.SetPixelData(ToRgba32(index), 0);
            texture.Apply(updateMipmaps: false);
            return texture;
        }

        /// <summary>
        /// Image <paramref name="index"/> as a PNG file with <see cref="Metadata"/> in it.
        /// </summary>
        public byte[] EncodeToPng(int index = 0) {
            var (width, height) = Size;
            byte[] png = ImageConversion.EncodeArrayToPNG(ToRgba32(index), GraphicsFormat.R8G8B8A8_UNorm, (uint)width, (uint)height);
            return Metadata == null ? png : PngMetadata.AddText(png, PngMetadata.Keyword, Metadata.Serialize());
        }

        /// <summary>
        /// Writes image <paramref name="index"/> to a PNG file at <paramref name="path"/>, with <see cref="Metadata"/> in it.
        /// </summary>
        public void SaveAsPng(string path, int index = 0) {
            File.WriteAllBytes(path, EncodeToPng(index));
        }

        private (int width, int height) Size => (ImageTensor.shape[3], ImageTensor.shape[2]);

        /// <summary>
        /// Image <paramref name="index"/> as RGBA bytes, bottom row first like texture data. One channel is gray.
        /// </summary>
        private byte[] ToRgba32(int index) {
            TensorShape shape = ImageTensor.shape;
            if (index < 0 || index >= shape[0]) {
                throw new ArgumentOutOfRangeException(nameof(index), $"The output has {shape[0]} images.");
            }
            int channels = shape[1], height = shape[2], width = shape[3];
            int plane = height * width;
            int start = index * channels * plane;
            float[] pixels = Pixels;
            var bytes = new byte[plane * 4];
            for (int y = 0; y < height; y++) {
                int row = (height - 1 - y) * width;
                for (int x = 0; x < width; x++) {
                    int i = y * width + x;
                    int o = (row + x) * 4;
                    for (int c = 0; c < 3; c++) {
                        float v = pixels[start + Math.Min(c, channels - 1) * plane + i];
                        bytes[o + c] = (byte)Math.Round(Math.Clamp(v, 0f, 1f) * 255f);
                    }
                    bytes[o + 3] = 255;
                }
            }
            return bytes;
        }

        public abstract void Dispose();
    }

    /// <summary>
    /// The images of an image pipeline, like diffusers' <c>ImagePipelineOutput</c>.
    /// </summary>
    public sealed class ImagePipelineOutput : PipelineOutput {

        /// <summary>The images, (batch, 3, height, width) in [0, 1].</summary>
        public Tensor<float> Images { get; }

        protected override Tensor<float> ImageTensor => Images;

        public ImagePipelineOutput(Tensor<float> images, Metadata metadata) : base(metadata) {
            Images = images ?? throw new ArgumentNullException(nameof(images));
        }

        public override void Dispose() {
            Images.Dispose();
        }
    }

    /// <summary>
    /// The depth of <see cref="MarigoldDepthPipeline"/>, like diffusers' <c>MarigoldDepthOutput</c>.
    /// <see cref="PipelineOutput.ToTexture"/> and <see cref="PipelineOutput.SaveAsPng"/> give the depth in gray.
    /// </summary>
    public sealed class MarigoldDepthOutput : PipelineOutput {

        /// <summary>The depth, (batch, 1, height, width) in [0, 1].</summary>
        public Tensor<float> Prediction { get; }

        /// <summary>The uncertainty of the ensemble, of the shape of <see cref="Prediction"/>, when
        /// <see cref="MarigoldDepthParameters.OutputUncertainty"/> was set; otherwise null.</summary>
        public Tensor<float> Uncertainty { get; }

        protected override Tensor<float> ImageTensor => Prediction;

        public MarigoldDepthOutput(Tensor<float> prediction, Tensor<float> uncertainty, Metadata metadata) : base(metadata) {
            Prediction = prediction ?? throw new ArgumentNullException(nameof(prediction));
            Uncertainty = uncertainty;
        }

        public override void Dispose() {
            Prediction.Dispose();
            Uncertainty?.Dispose();
        }
    }
}
