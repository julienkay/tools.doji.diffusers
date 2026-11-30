using System;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    public enum Resample {
        Nearest,
        Bilinear,
        Bicubic,
        Lanczos
    }

    /// <summary>
    /// Image processor for VAE.
    /// </summary>
    public class VaeImageProcessor : IDisposable {

        internal Ops _ops;

        private bool _doNormalize;
        private int _vaeScaleFactor;

        /// <param name="doResize">
        /// Whether to downscale the image's (height, width) dimensions to multiples of <paramref name="vaeScaleFactor"/>.
        /// Can accept `height` and `width` arguments from the <c>preprocess</c> method of diffusers.</param>
        /// <param name="vaeScaleFactor"> VAE scale factor. If `do_resize` is `True`, the image is automatically resized
        /// to multiples of this factor.</param>
        /// <param name="resample">Resampling filter to use when resizing the image.</param>
        /// <param name="doNormalize">Whether to normalize the image to [-1,1].</param>
        /// <param name="doBinarize">Whether to binarize the image to 0/1.</param>
        /// <param name="doConvertRgb">Whether to convert the images to RGB format.</param>
        /// <param name="doConvertGrayscale">Whether to convert the images to grayscale format.</param>
        public VaeImageProcessor(
            bool doResize = true,
            int vaeScaleFactor = 8,
            Resample resample = Resample.Lanczos,
            bool doNormalize = true,
            bool doBinarize = false,
            bool doConvertRgb = false,
            bool doConvertGrayscale = false,
            BackendType backend = BackendType.GPUCompute)
        {
            _doNormalize = doNormalize;
            _vaeScaleFactor = vaeScaleFactor;
            if (doConvertRgb && doConvertGrayscale) {
                doConvertRgb = false;
                throw new ArgumentException("`do_convert_rgb` and `do_convert_grayscale` can not both be set to `True`," +
                " if you intended to convert the image into RGB format, please set `do_convert_grayscale = False`." +
                " if you intended to convert the image into grayscale format, please set `do_convert_rgb = False`");
            }
            _ops = new Ops(backend);
        }

        /// <summary>
        /// Prepares an image for the VAE encoder.
        /// </summary>
        /// <param name="image">RGB image of shape (batch, 3, height, width) with values in [0,1].</param>
        /// <param name="height">Target height. -1 uses the image height.</param>
        /// <param name="width">Target width. -1 uses the image width.</param>
        /// <remarks>
        /// Like diffusers, the target size is rounded down to a multiple of the VAE scale factor,
        /// and the image is resized to it with nearest-neighbor sampling.
        /// </remarks>
        public Tensor<float> PreProcess(
            Tensor<float> image,
            int height = -1,
            int width = -1)
        {
            TensorShape shape = image.shape;
            if (shape.rank != 4 || shape[1] != 3) {
                throw new ArgumentException($"Expected an RGB image of shape (batch, 3, height, width), got {shape}.", nameof(image));
            }

            // get_default_height_width
            height = height > 0 ? height : shape[2];
            width = width > 0 ? width : shape[3];
            height -= height % _vaeScaleFactor;
            width -= width % _vaeScaleFactor;
            if (height != shape[2] || width != shape[3]) {
                image = Resize(image, height, width);
            }

            // expected range [0,1], normalize to [-1,1]
            if (_doNormalize) {
                image = Normalize(image);
            }
            _ops.ExecuteCommandBufferAndClear();
            return image;
        }

        public Tensor<float> PostProcess(Tensor<float> image, bool? doDenormalize = null) {
            if (doDenormalize == true || _doNormalize) {
                image = Denormalize(image);
            }
            _ops.ExecuteCommandBufferAndClear();
            return image;
        }

        /// <summary>
        /// Resizes an image tensor like torch.nn.functional.interpolate with its default 'nearest' mode.
        /// </summary>
        private Tensor<float> Resize(Tensor<float> image, int height, int width) {
            if (height <= 0 || width <= 0) {
                throw new ArgumentException($"The image is smaller than the VAE scale factor {_vaeScaleFactor}: {image.shape[2]}x{image.shape[3]}.", nameof(image));
            }
            float scaleH = Scale(image.shape[2], height);
            float scaleW = Scale(image.shape[3], width);
            return _ops.Resize(image, new float[] { 1f, 1f, scaleH, scaleW }, InterpolationMode.Nearest, NearestMode.Floor, CoordTransformMode.Asymmetric);
        }

        /// <summary>
        /// The scale that turns <paramref name="from"/> into exactly <paramref name="to"/>
        /// when the output size is floor(from * scale).
        /// </summary>
        private static float Scale(int from, int to) {
            float scale = (float)to / from;
            return (int)(from * scale) == to ? scale : (to + 0.5f) / from;
        }

        /// <summary>
        /// Normalize an image tensor from [0,1] to [-1,1].
        /// </summary>
        private Tensor<float> Normalize(Tensor<float> image) {
            return _ops.Mad(image, 2.0f, -1.0f);
        }

        /// <summary>
        /// Denormalize an image tensor from [-1,1] to [0,1].
        /// </summary>
        private Tensor<float> Denormalize(Tensor<float> image) {
            return _ops.Mad(image, 0.5f, 0.5f);
        }

        public void Dispose() {
            _ops?.Dispose();
        }
    }
}