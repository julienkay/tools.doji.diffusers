using Doji.AI.ModelHub;
using Doji.Downloads;
using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    public class VaeDecoder : ModelRunner, IModel<VaeConfig> {

        public VaeConfig Config { get; }

        /// <summary>
        /// Whether to decode large latents in overlapping tiles and blend them, like diffusers' <c>enable_tiling</c>.
        /// The GPU memory of a decode then depends on <see cref="TileSize"/>, not on the image size. The tiles can
        /// differ a little in tone, but the blending hides the seams.
        /// </summary>
        public bool UseTiling { get; set; }

        /// <summary>
        /// The size of a tile in pixels. Images up to this size are decoded in one piece. The default is the sample
        /// size of the config.
        /// </summary>
        public int TileSize { get; set; }

        /// <summary>The part of a tile that overlaps the next one, as in diffusers.</summary>
        private const float TileOverlap = 0.25f;

        /// <summary>The pixels per latent of the decoder's input.</summary>
        private int ScaleFactor => (1 << ((Config.BlockOutChannels?.Length ?? 4) - 1)) * (Config.PatchSize?[0] ?? 1);

        /// <summary>
        /// Whether the decoder runs its 3 x 3 Convs as Winograd F(4 x 4, 3 x 3) and its Convs with few output channels
        /// with the kernels of sentis-utils (<c>WinogradConv</c>, <c>NarrowConv</c>), on the GPU. Faster; the output
        /// differs by rounding, far below one step of an 8-bit pixel. Set it before the first decode. Default true.
        /// </summary>
        public bool FastConvolutions { get; set; } = true;

        protected override ModelOptimizations Optimizations =>
            FastConvolutions ? new ModelOptimizations { WinogradConv = true, NarrowConv = true } : null;

        /// <summary>The output of the last tiled decode, which this decoder owns.</summary>
        private Tensor<float> _tiled;

        public VaeDecoder(Model model, VaeConfig config, BackendType backend = BackendType.GPUCompute)
            : base(model, backend, layersPerFrame: 50) {
            Config = config ?? new VaeConfig();
            TileSize = Config.SampleSize > 0 ? Config.SampleSize : 512;
        }

        /// <summary>
        /// A model whose weights stay in <paramref name="file"/> until its worker needs them. It disposes the file.
        /// </summary>
        public VaeDecoder(ModelFile file, VaeConfig config, BackendType backend = BackendType.GPUCompute)
            : base(file, backend, layersPerFrame: 50) {
            Config = config ?? new VaeConfig();
            TileSize = Config.SampleSize > 0 ? Config.SampleSize : 512;
        }

        /// <summary>
        /// Decodes the latents. The output belongs to the decoder: the next decode overwrites it.
        /// </summary>
        public Tensor<float> Execute(Tensor<float> latentSample) {
            return SyncTask.Run(ExecuteAsync(latentSample, sync: true));
        }

        public async Task<Tensor<float>> ExecuteAsync(Tensor<float> latentSample, bool sync = false) {
            int tile = Math.Max(1, TileSize / ScaleFactor);
            if (UseTiling && (latentSample.shape[2] > tile || latentSample.shape[3] > tile)) {
                return GpuTiling && Backend == BackendType.GPUCompute
                    ? await GpuTiledDecodeAsync(latentSample, tile, sync)
                    : await TiledDecodeAsync(latentSample, tile, sync);
            }
            SetInput(0, latentSample);
            await RunAsync(sync);
            return Worker.PeekOutput("sample") as Tensor<float>;
        }

        /// <summary>
        /// Decodes overlapping tiles of <paramref name="tile"/> latents, blends each with the tiles above and to
        /// the left of it, and joins them, as diffusers' <c>tiled_decode</c> does.
        /// </summary>
        private async Task<Tensor<float>> TiledDecodeAsync(Tensor<float> latents, int tile, bool sync) {
            TensorShape shape = latents.shape;
            int batch = shape[0], channels = shape[1], height = shape[2], width = shape[3];
            float[] z = latents.DownloadToArray();
            int stride = (int)(tile * (1 - TileOverlap));
            int scale = ScaleFactor;
            int tileSample = tile * scale;
            int blend = (int)(tileSample * TileOverlap);
            int limit = tileSample - blend;

            var rows = new List<List<Image>>();
            for (int i = 0; i < height; i += stride) {
                var row = new List<Image>();
                for (int j = 0; j < width; j += stride) {
                    int h = Math.Min(tile, height - i), w = Math.Min(tile, width - j);
                    var part = new float[batch * channels * h * w];
                    for (int b = 0; b < batch * channels; b++) {
                        for (int y = 0; y < h; y++) {
                            Array.Copy(z, (b * height + i + y) * width + j, part, (b * h + y) * w, w);
                        }
                    }
                    using var input = new Tensor<float>(new TensorShape(batch, channels, h, w), part);
                    SetInput(0, input);
                    await RunAsync(sync);
                    var output = (Tensor<float>)Worker.PeekOutput("sample");
                    row.Add(new Image(output.DownloadToArray(), output.shape));
                }
                rows.Add(row);
            }

            int outChannels = rows[0][0].Channels;
            var result = new float[batch * outChannels * height * scale * width * scale];
            int outWidth = width * scale;
            int top = 0;
            for (int i = 0; i < rows.Count; i++) {
                int left = 0, rowHeight = 0;
                for (int j = 0; j < rows[i].Count; j++) {
                    Image image = rows[i][j];
                    if (i > 0) {
                        BlendVertical(rows[i - 1][j], image, blend);
                    }
                    if (j > 0) {
                        BlendHorizontal(rows[i][j - 1], image, blend);
                    }
                    // The last tiles can reach past the image: cut them at its edge.
                    int h = Math.Min(Math.Min(limit, image.Height), height * scale - top), w = Math.Min(Math.Min(limit, image.Width), outWidth - left);
                    for (int c = 0; c < batch * outChannels; c++) {
                        for (int y = 0; y < h; y++) {
                            Array.Copy(image.Data, (c * image.Height + y) * image.Width, result, (c * height * scale + top + y) * outWidth + left, w);
                        }
                    }
                    left += w;
                    rowHeight = h;
                }
                top += rowHeight;
            }
            _tiled?.Dispose();
            _tiled = new Tensor<float>(new TensorShape(batch, outChannels, height * scale, width * scale), result);
            return _tiled;
        }

        /// <summary>
        /// Whether a tiled decode on the GPU backend keeps the tiles on the GPU: it blends them there and writes them
        /// into the output in place, with no readback of a tile. False runs <see cref="TiledDecodeAsync"/> on the CPU.
        /// </summary>
        internal bool GpuTiling { get; set; } = true;

        /// <summary>
        /// <see cref="TiledDecodeAsync"/> on the GPU, with the same tiles, blends and order. Only the tiles of the row
        /// above and of the current row stay in memory; each tile is written into the output once it is blended.
        /// </summary>
        private async Task<Tensor<float>> GpuTiledDecodeAsync(Tensor<float> latents, int tile, bool sync) {
            TensorShape shape = latents.shape;
            int batch = shape[0], height = shape[2], width = shape[3];
            int stride = (int)(tile * (1 - TileOverlap));
            int scale = ScaleFactor;
            int tileSample = tile * scale;
            int blend = (int)(tileSample * TileOverlap);
            int limit = tileSample - blend;

            using var ops = new Ops(BackendType.GPUCompute);
            Tensor<float> result = null;
            List<Tensor<float>> above = null;
            int top = 0;
            try {
                for (int i = 0; i < height; i += stride) {
                    var row = new List<Tensor<float>>();
                    int left = 0, rowHeight = 0;
                    for (int j = 0; j < width; j += stride) {
                        int h = Math.Min(tile, height - i), w = Math.Min(tile, width - j);
                        var part = ops.Split(ops.Split(latents, 2, i, i + h), 3, j, j + w);
                        ops.ExecuteCommandBufferAndClear();
                        SetInput(0, part);
                        await RunAsync(sync);
                        var image = (Tensor<float>)ops.TakeOwnership(ops.Copy(Worker.PeekOutput("sample")));
                        row.Add(image);
                        if (result == null) {
                            result = (Tensor<float>)ops.TakeOwnership(
                                ops.Zeros<float>(new TensorShape(batch, image.shape[1], height * scale, width * scale)));
                        }
                        if (i > 0) {
                            Blend(ops, above[row.Count - 1], image, 2, blend);
                        }
                        if (j > 0) {
                            Blend(ops, row[row.Count - 2], image, 3, blend);
                        }
                        int th = Math.Min(Math.Min(limit, image.shape[2]), height * scale - top);
                        int tw = Math.Min(Math.Min(limit, image.shape[3]), width * scale - left);
                        ops.WriteSlice(ops.Split(ops.Split(image, 2, 0, th), 3, 0, tw), result, new[] { top, left }, new[] { 2, 3 });
                        // The copy of the worker's output must run before the next tile overwrites it.
                        ops.ExecuteCommandBufferAndClear();
                        ops.FlushTensors();
                        left += tw;
                        rowHeight = th;
                    }
                    Dispose(above);
                    above = row;
                    top += rowHeight;
                }
            } catch {
                result?.Dispose();
                throw;
            } finally {
                Dispose(above);
            }
            _tiled?.Dispose();
            _tiled = result;
            return _tiled;

            static void Dispose(List<Tensor<float>> tensors) {
                if (tensors != null) {
                    foreach (var t in tensors) {
                        t.Dispose();
                    }
                }
            }
        }

        /// <summary>
        /// Fades the end of <paramref name="a"/> along <paramref name="axis"/> (2 for height, 3 for width) into the
        /// start of <paramref name="b"/>, in place, with the weights of <see cref="BlendVertical"/>.
        /// </summary>
        private static void Blend(Ops ops, Tensor<float> a, Tensor<float> b, int axis, int extent) {
            extent = Math.Min(Math.Min(a.shape[axis], b.shape[axis]), extent);
            if (extent <= 0) {
                return;
            }
            var t = new float[extent];
            var u = new float[extent];
            for (int k = 0; k < extent; k++) {
                t[k] = (float)k / extent;
                u[k] = 1 - t[k];
            }
            var rampShape = axis == 2 ? new TensorShape(1, 1, extent, 1) : new TensorShape(1, 1, 1, extent);
            using var tb = new Tensor<float>(rampShape, t);
            using var ta = new Tensor<float>(rampShape, u);
            var aEnd = ops.Split(a, axis, a.shape[axis] - extent, a.shape[axis]);
            var bStart = ops.Split(b, axis, 0, extent);
            if (axis == 2 && a.shape[3] != b.shape[3]) {
                aEnd = ops.Split(aEnd, 3, 0, b.shape[3]);
            } else if (axis == 3 && a.shape[2] != b.shape[2]) {
                aEnd = ops.Split(aEnd, 2, 0, b.shape[2]);
            }
            ops.WriteSlice(ops.Add(ops.Mul(aEnd, ta), ops.Mul(bStart, tb)), b, new[] { 0 }, new[] { axis });
            ops.ExecuteCommandBufferAndClear();
        }

        /// <summary>
        /// Fades the bottom of <paramref name="a"/> into the top of <paramref name="b"/>, in place.
        /// </summary>
        private static void BlendVertical(Image a, Image b, int extent) {
            extent = Math.Min(Math.Min(a.Height, b.Height), extent);
            for (int c = 0; c < b.Planes; c++) {
                for (int y = 0; y < extent; y++) {
                    float t = (float)y / extent;
                    int ai = (c * a.Height + a.Height - extent + y) * a.Width, bi = (c * b.Height + y) * b.Width;
                    for (int x = 0; x < b.Width; x++) {
                        b.Data[bi + x] = a.Data[ai + x] * (1 - t) + b.Data[bi + x] * t;
                    }
                }
            }
        }

        /// <summary>
        /// Fades the right of <paramref name="a"/> into the left of <paramref name="b"/>, in place.
        /// </summary>
        private static void BlendHorizontal(Image a, Image b, int extent) {
            extent = Math.Min(Math.Min(a.Width, b.Width), extent);
            for (int c = 0; c < b.Planes; c++) {
                for (int y = 0; y < b.Height; y++) {
                    int ai = (c * a.Height + y) * a.Width + a.Width - extent, bi = (c * b.Height + y) * b.Width;
                    for (int x = 0; x < extent; x++) {
                        float t = (float)x / extent;
                        b.Data[bi + x] = a.Data[ai + x] * (1 - t) + b.Data[bi + x] * t;
                    }
                }
            }
        }

        /// <summary>
        /// A decoded tile on the CPU, in NCHW order.
        /// </summary>
        private sealed class Image {
            public readonly float[] Data;
            public readonly int Channels, Height, Width;
            /// <summary>The number of 2D planes: the batch size times the channels.</summary>
            public readonly int Planes;

            public Image(float[] data, TensorShape shape) {
                Data = data;
                Channels = shape[1];
                Height = shape[2];
                Width = shape[3];
                Planes = shape[0] * shape[1];
            }
        }

        public override void Dispose() {
            _tiled?.Dispose();
            _tiled = null;
            base.Dispose();
        }

        /// <summary>
        /// Loads the VAE decoder of a diffusion model through AI Model Hub.
        /// </summary>
        internal static async Task<VaeDecoder> FromPretrainedAsync(ModelRepository files, BackendType backend) {
            if (files.HasModel("vae_decoder")) {
                return await IModel<VaeConfig>.FromPretrainedAsync<VaeDecoder>(files, "vae_decoder", backend);
            }
            // diffusers' own format: the encoder and the decoder in one file of the part vae.
            var config = await files.ReadJsonAsync<VaeConfig>("vae/config.json");
            string path = await files.GetSafetensorsFileAsync("vae");
            return new VaeDecoder(DiffusersWeights.VaeDecoder(path, config), config, backend);
        }

        /// <summary>
        /// Loads the VAE decoder of FLUX.2 and FLUX.3 from a <c>.safetensors</c> file, with the tensor names of
        /// diffusers' <c>AutoencoderKLFlux2</c> (<c>vae/diffusion_pytorch_model.safetensors</c>) or of Black Forest
        /// Labs (<c>ae.safetensors</c>), for example <c>vae/ae.safetensors</c> of
        /// <c>AtomicChat/FLUX-3-Image-Klein-GGUF</c>. Pass it to <see cref="Flux3KleinPipeline.FromSingleFile"/>.
        /// Without waiting: works in the Editor and for bundled or already downloaded models on Windows, macOS, Linux,
        /// and iOS.
        /// </summary>
        /// <param name="modelId">The repository of the file, declared in a model-hub-manifest.json.</param>
        /// <param name="file">The <c>.safetensors</c> file in the repository.</param>
        public static VaeDecoder FromSingleFile(string modelId, string file, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadSingleFileAsync(modelId, file, true, backend, null, default));
        }

        /// <inheritdoc cref="FromSingleFile"/>
        /// <remarks>Works on every platform except the Web.</remarks>
        public static Task<VaeDecoder> FromSingleFileAsync(string modelId, string file, BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadSingleFileAsync(modelId, file, false, backend, progress, cancellationToken);
        }

        private static async Task<VaeDecoder> LoadSingleFileAsync(string modelId, string file, bool sync, BackendType backend,
            IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            var files = await DiffusionPipeline.OpenAsync(modelId, HubRequest.Files(modelId, file), sync, progress, cancellationToken);
            return FromSafetensors(await files.GetFilePathAsync(file), backend);
        }

        /// <summary>Loads the VAE decoder from the <c>.safetensors</c> file at <paramref name="path"/>.</summary>
        internal static VaeDecoder FromSafetensors(string path, BackendType backend) {
            var (model, config) = Flux2VaeSafetensors.Build(path);
            return new VaeDecoder(model, config, backend);
        }
    }
}
