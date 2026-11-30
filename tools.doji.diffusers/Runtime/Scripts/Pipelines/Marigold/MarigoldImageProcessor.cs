using System;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The resampling methods of <see cref="MarigoldImageProcessor"/>, the modes of <c>torch.nn.functional.interpolate</c>.
    /// </summary>
    public enum ResampleMethod { Nearest, NearestExact, Bilinear, Bicubic, Area }

    /// <summary>
    /// diffusers' <c>MarigoldImageProcessor</c>: prepares images for <see cref="MarigoldDepthPipeline"/> and resizes its
    /// predictions. It works on the CPU, on images of shape (batch, channels, height, width). The resizes give the
    /// results of <c>torch.nn.functional.interpolate</c>, antialiasing included.
    /// </summary>
    public class MarigoldImageProcessor {

        public int VaeScaleFactor { get; }
        public bool DoNormalize { get; }
        public bool DoRangeCheck { get; }

        public MarigoldImageProcessor(int vaeScaleFactor = 8, bool doNormalize = true, bool doRangeCheck = true) {
            VaeScaleFactor = vaeScaleFactor;
            DoNormalize = doNormalize;
            DoRangeCheck = doRangeCheck;
        }

        /// <summary>
        /// Checks the range of the image, normalizes it to [-1, 1], resizes it so that its longer edge is
        /// <paramref name="processingResolution"/> (unless that is null or 0), and pads it to a multiple of the VAE
        /// scale factor. A one-channel image becomes a three-channel image.
        /// </summary>
        /// <param name="image">Images in [0, 1] of shape (batch, 1 or 3, height, width), or (1 or 3, height, width).</param>
        /// <returns>The image, a new CPU tensor that the caller disposes; the padding at the bottom and the right;
        /// and the size of the image before resizing.</returns>
        public (Tensor<float> image, (int height, int width) padding, (int height, int width) originalResolution) Preprocess(
            Tensor<float> image, int? processingResolution = null, ResampleMethod resampleMethodInput = ResampleMethod.Bilinear)
        {
            ImageArray x = LoadImageCanonical(image);
            var originalResolution = (x.H, x.W);
            if (DoRangeCheck) {
                CheckImageValuesRange(x.Data);
            }
            if (DoNormalize) {
                for (int i = 0; i < x.Data.Length; i++) {
                    x.Data[i] = x.Data[i] * 2.0f - 1.0f;
                }
            }
            if (processingResolution is int resolution && resolution > 0) {
                x = ResizeToMaxEdge(x, resolution, resampleMethodInput);
            }
            var (padded, padding) = PadImage(x, VaeScaleFactor);
            return (padded.ToTensor(), padding, originalResolution);
        }

        /// <summary>
        /// <c>torch.nn.functional.interpolate</c> to <paramref name="size"/>, with antialiasing for
        /// <see cref="ResampleMethod.Bilinear"/> and <see cref="ResampleMethod.Bicubic"/> when <paramref name="isAA"/>.
        /// </summary>
        /// <returns>A new CPU tensor that the caller disposes.</returns>
        public static Tensor<float> ResizeAntialias(Tensor<float> image, (int height, int width) size, ResampleMethod mode, bool isAA = false) {
            return ResizeAntialias(ImageArray.From(image), size.height, size.width, mode, isAA).ToTensor();
        }

        /// <summary>
        /// Resizes the image so that its longer edge is <paramref name="maxEdgeSize"/>, with antialiasing.
        /// </summary>
        /// <returns>A new CPU tensor that the caller disposes.</returns>
        public static Tensor<float> ResizeToMaxEdge(Tensor<float> image, int maxEdgeSize, ResampleMethod mode) {
            return ResizeToMaxEdge(ImageArray.From(image), maxEdgeSize, mode).ToTensor();
        }

        /// <summary>
        /// Removes the padding that <see cref="Preprocess"/> added.
        /// </summary>
        /// <returns>A new CPU tensor that the caller disposes.</returns>
        public static Tensor<float> UnpadImage(Tensor<float> image, (int height, int width) padding) {
            return UnpadImage(ImageArray.From(image), padding).ToTensor();
        }

        internal static ImageArray ResizeAntialias(ImageArray image, int height, int width, ResampleMethod mode, bool isAA) {
            bool antialias = isAA && (mode == ResampleMethod.Bilinear || mode == ResampleMethod.Bicubic);
            var rows = TorchInterpolation.Weights(image.H, height, mode, antialias);
            var cols = TorchInterpolation.Weights(image.W, width, mode, antialias);
            return TorchInterpolation.Apply(image, rows, cols);
        }

        internal static ImageArray ResizeToMaxEdge(ImageArray image, int maxEdgeSize, ResampleMethod mode) {
            int maxOrig = Math.Max(image.H, image.W);
            int newH = image.H * maxEdgeSize / maxOrig;
            int newW = image.W * maxEdgeSize / maxOrig;
            if (newH == 0 || newW == 0) {
                throw new ArgumentException($"Extreme aspect ratio of the input image: [{image.W} x {image.H}]");
            }
            return ResizeAntialias(image, newH, newW, mode, isAA: true);
        }

        /// <summary>
        /// Pads the bottom and the right of the image to a multiple of <paramref name="align"/> by repeating its last row
        /// and column.
        /// </summary>
        internal static (ImageArray image, (int height, int width) padding) PadImage(ImageArray image, int align) {
            int ph = (align - image.H % align) % align;
            int pw = (align - image.W % align) % align;
            if (ph == 0 && pw == 0) {
                return (image, (0, 0));
            }
            var padded = new ImageArray(image.N, image.C, image.H + ph, image.W + pw);
            for (int p = 0; p < image.N * image.C; p++) {
                for (int y = 0; y < padded.H; y++) {
                    int sy = Math.Min(y, image.H - 1);
                    for (int x = 0; x < padded.W; x++) {
                        padded.Data[(p * padded.H + y) * padded.W + x] = image.Data[(p * image.H + sy) * image.W + Math.Min(x, image.W - 1)];
                    }
                }
            }
            return (padded, (ph, pw));
        }

        internal static ImageArray UnpadImage(ImageArray image, (int height, int width) padding) {
            if (padding.height == 0 && padding.width == 0) {
                return image;
            }
            var unpadded = new ImageArray(image.N, image.C, image.H - padding.height, image.W - padding.width);
            for (int p = 0; p < image.N * image.C; p++) {
                for (int y = 0; y < unpadded.H; y++) {
                    Array.Copy(image.Data, (p * image.H + y) * image.W, unpadded.Data, (p * unpadded.H + y) * unpadded.W, unpadded.W);
                }
            }
            return unpadded;
        }

        private static ImageArray LoadImageCanonical(Tensor<float> image) {
            if (image == null) {
                throw new ArgumentNullException(nameof(image));
            }
            ImageArray x = ImageArray.From(image);
            if (x.C == 1) {
                var rgb = new ImageArray(x.N, 3, x.H, x.W);
                int plane = x.H * x.W;
                for (int n = 0; n < x.N; n++) {
                    for (int c = 0; c < 3; c++) {
                        Array.Copy(x.Data, n * plane, rgb.Data, (n * 3 + c) * plane, plane);
                    }
                }
                x = rgb;
            }
            if (x.C != 3) {
                throw new ArgumentException($"Input image is not 1- or 3-channel: {image.shape}.");
            }
            return x;
        }

        private static void CheckImageValuesRange(float[] data) {
            foreach (float v in data) {
                if (v < 0.0f || v > 1.0f) {
                    throw new ArgumentException("Input image data is partially outside of the [0,1] range.");
                }
            }
        }
    }

    /// <summary>
    /// Images of shape (N, C, H, W) in a managed array.
    /// </summary>
    internal sealed class ImageArray {

        public readonly float[] Data;
        public readonly int N, C, H, W;

        public ImageArray(int n, int c, int h, int w, float[] data = null) {
            N = n; C = c; H = h; W = w;
            Data = data ?? new float[n * c * h * w];
        }

        public static ImageArray From(Tensor<float> tensor) {
            TensorShape s = tensor.shape;
            if (s.rank == 3) {
                return new ImageArray(1, s[0], s[1], s[2], tensor.DownloadToArray());
            }
            if (s.rank != 4) {
                throw new ArgumentException($"Invalid input dimensions; shape={s}.");
            }
            return new ImageArray(s[0], s[1], s[2], s[3], tensor.DownloadToArray());
        }

        public Tensor<float> ToTensor() => new(new TensorShape(N, C, H, W), Data);
    }

    /// <summary>
    /// The separable weights of <c>torch.nn.functional.interpolate</c> without <c>align_corners</c>, on the CPU.
    /// </summary>
    internal static class TorchInterpolation {

        /// <summary>For each output index, the input indices and their weights.</summary>
        internal readonly struct AxisWeights {
            public readonly int[][] Index;
            public readonly float[][] Weight;
            public AxisWeights(int size) { Index = new int[size][]; Weight = new float[size][]; }
        }

        public static AxisWeights Weights(int inSize, int outSize, ResampleMethod mode, bool antialias) {
            var result = new AxisWeights(outSize);
            float scale = (float)inSize / outSize;
            for (int i = 0; i < outSize; i++) {
                switch (mode) {
                    case ResampleMethod.Nearest:
                        Set(result, i, Math.Min((int)MathF.Floor(i * scale), inSize - 1));
                        break;
                    case ResampleMethod.NearestExact:
                        Set(result, i, Math.Min((int)MathF.Floor((i + 0.5f) * scale), inSize - 1));
                        break;
                    case ResampleMethod.Area: {
                        int start = (int)((long)i * inSize / outSize);
                        int end = (int)(((long)(i + 1) * inSize + outSize - 1) / outSize);
                        var index = new int[end - start];
                        var weight = new float[end - start];
                        for (int j = 0; j < index.Length; j++) {
                            index[j] = start + j;
                            weight[j] = 1.0f / index.Length;
                        }
                        result.Index[i] = index;
                        result.Weight[i] = weight;
                        break;
                    }
                    case ResampleMethod.Bilinear when antialias:
                        Antialias(result, i, inSize, scale, 2, Triangle);
                        break;
                    case ResampleMethod.Bicubic when antialias:
                        Antialias(result, i, inSize, scale, 4, CubicAntialias);
                        break;
                    case ResampleMethod.Bilinear:
                        Bilinear(result, i, inSize, outSize, scale);
                        break;
                    case ResampleMethod.Bicubic:
                        Bicubic(result, i, inSize, scale);
                        break;
                    default:
                        throw new ArgumentException($"Unsupported resample method {mode}.");
                }
            }
            return result;
        }

        private static void Set(AxisWeights w, int i, int index) {
            w.Index[i] = new[] { index };
            w.Weight[i] = new[] { 1.0f };
        }

        private static void Bilinear(AxisWeights w, int i, int inSize, int outSize, float scale) {
            if (inSize == outSize) {
                Set(w, i, i);
                return;
            }
            float real = Math.Max(scale * (i + 0.5f) - 0.5f, 0.0f);
            int i0 = Math.Min((int)MathF.Floor(real), inSize - 1);
            float lambda1 = Math.Min(Math.Max(real - i0, 0.0f), 1.0f);
            int i1 = i0 + (i0 < inSize - 1 ? 1 : 0);
            w.Index[i] = new[] { i0, i1 };
            w.Weight[i] = new[] { 1.0f - lambda1, lambda1 };
        }

        private static void Bicubic(AxisWeights w, int i, int inSize, float scale) {
            const float A = -0.75f;
            float real = scale * (i + 0.5f) - 0.5f;
            int x = (int)MathF.Floor(real);
            float t = real - x;
            w.Index[i] = new int[4];
            for (int k = 0; k < 4; k++) {
                w.Index[i][k] = Math.Clamp(x - 1 + k, 0, inSize - 1);
            }
            float t2 = 1.0f - t;
            w.Weight[i] = new[] { Cubic2(t + 1.0f, A), Cubic1(t, A), Cubic1(t2, A), Cubic2(t2 + 1.0f, A) };
        }

        private static float Cubic1(float x, float a) => ((a + 2) * x - (a + 3)) * x * x + 1;
        private static float Cubic2(float x, float a) => ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;

        private static double Triangle(double x) {
            x = Math.Abs(x);
            return x < 1.0 ? 1.0 - x : 0.0;
        }

        /// <summary>The bicubic filter of torch's antialiasing, with a = -0.5 like PIL.</summary>
        private static double CubicAntialias(double x) {
            const double a = -0.5;
            x = Math.Abs(x);
            if (x < 1.0) {
                return ((a + 2) * x - (a + 3)) * x * x + 1;
            }
            if (x < 2.0) {
                return (((x - 5) * x + 8) * x - 4) * a;
            }
            return 0.0;
        }

        /// <summary>The weights of torch's antialiased interpolation (<c>_compute_weights_aa</c>).</summary>
        private static void Antialias(AxisWeights w, int i, int inSize, float scale, int interpSize, Func<double, double> filter) {
            double support = scale >= 1.0 ? interpSize * 0.5 * scale : interpSize * 0.5;
            double center = scale * (i + 0.5);
            double invScale = scale >= 1.0 ? 1.0 / scale : 1.0;
            int xmin = Math.Max((int)(center - support + 0.5), 0);
            int xsize = Math.Min((int)(center + support + 0.5), inSize) - xmin;
            var weights = new double[xsize];
            double total = 0.0;
            for (int j = 0; j < xsize; j++) {
                weights[j] = filter((j + xmin - center + 0.5) * invScale);
                total += weights[j];
            }
            w.Index[i] = new int[xsize];
            w.Weight[i] = new float[xsize];
            for (int j = 0; j < xsize; j++) {
                w.Index[i][j] = xmin + j;
                w.Weight[i][j] = (float)(total != 0.0 ? weights[j] / total : 0.0);
            }
        }

        /// <summary>Resizes the width with <paramref name="cols"/>, then the height with <paramref name="rows"/>.</summary>
        public static ImageArray Apply(ImageArray image, AxisWeights rows, AxisWeights cols) {
            int outH = rows.Index.Length, outW = cols.Index.Length;
            var tmp = new float[image.H * outW];
            var result = new ImageArray(image.N, image.C, outH, outW);
            for (int p = 0; p < image.N * image.C; p++) {
                int src = p * image.H * image.W;
                for (int y = 0; y < image.H; y++) {
                    for (int x = 0; x < outW; x++) {
                        int[] index = cols.Index[x];
                        float[] weight = cols.Weight[x];
                        float sum = 0.0f;
                        for (int k = 0; k < index.Length; k++) {
                            sum += weight[k] * image.Data[src + y * image.W + index[k]];
                        }
                        tmp[y * outW + x] = sum;
                    }
                }
                int dst = p * outH * outW;
                for (int y = 0; y < outH; y++) {
                    int[] index = rows.Index[y];
                    float[] weight = rows.Weight[y];
                    for (int x = 0; x < outW; x++) {
                        float sum = 0.0f;
                        for (int k = 0; k < index.Length; k++) {
                            sum += weight[k] * tmp[index[k] * outW + x];
                        }
                        result.Data[dst + y * outW + x] = sum;
                    }
                }
            }
            return result;
        }
    }
}
