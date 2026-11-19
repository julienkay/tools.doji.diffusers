using Doji.AI.Transformers;
using Doji.Downloads;
using System;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Contains logic related to pipeline loading
    /// </summary>
    public static class PipelineUtils {

        /// <summary>
        /// Turns this pipeline into another pipeline of type <typeparamref name="T"/> reusing its components where applicable.
        /// </summary>
        /// <remarks>
        /// Turning a txt2img pipeline into an img2img pipeline loads the VAE encoder without waiting.
        /// On Android and the Web, or for models that download at runtime, load the img2img pipeline
        /// with <c>FromPretrainedAsync</c> instead.
        /// </remarks>
        public static T As<T>(this DiffusionPipeline pipe) where T : IDiffusionPipeline {
            if (pipe is T p) {
                return p;
            }
            if (typeof(T) == typeof(ITxt2ImgPipeline)) {
                return pipe switch {
                    StableDiffusionImg2ImgPipeline => (T)(new StableDiffusionPipeline(pipe) as ITxt2ImgPipeline),
                    StableDiffusionXLImg2ImgPipeline => (T)(new StableDiffusionXLPipeline(pipe) as ITxt2ImgPipeline),
                    _ => throw new NotImplementedException($"Conversion to {typeof(T).Name} not yet implemented for {pipe.GetType().Name}")
                };
            } else if (typeof(T) == typeof(IImg2ImgPipeline)) {
                return pipe switch {
                    StableDiffusionPipeline => (T)(new StableDiffusionImg2ImgPipeline(pipe) as IImg2ImgPipeline),
                    StableDiffusionXLPipeline => (T)(new StableDiffusionXLImg2ImgPipeline(pipe) as IImg2ImgPipeline),
                    _ => throw new NotImplementedException($"Conversion to {typeof(T).Name} not yet implemented for {pipe.GetType().Name}")
                };
            } else {
                throw new ArgumentException($"Unknown pipeline interface {typeof(T).Name}");
            }
        }
    }

    /// <summary>
    /// Loading of pretrained pipelines. All model files come from AI Model Hub (<c>tools.doji.model-hub</c>):
    /// the model must be listed in a <c>model-hub-manifest.json</c> (the package's own, or the project's in
    /// Project Settings > Doji > AI > AI Model Hub) and downloaded in Window > AI Model Hub.
    /// </summary>
    public partial class DiffusionPipeline {

        internal static Task<PipelineConfig> LoadPipelineConfigAsync(PretrainedFiles files) {
            return files.ReadJsonAsync<PipelineConfig>(DiffusionModel.ModelIndex);
        }

        internal static async Task<ClipTokenizer> LoadTokenizerAsync(PretrainedFiles files, string vocabPath, string mergesPath, string tokenizerConfigPath) {
            var vocab = await files.ReadJsonAsync<Vocab>(vocabPath);
            var merges = await files.ReadTextAsync(mergesPath);
            var tokenizerConfig = await files.ReadJsonAsync<TokenizerConfig>(tokenizerConfigPath);
            return new ClipTokenizer(vocab, merges, tokenizerConfig);
        }

        internal static Task<ClipTokenizer> LoadTokenizerAsync(PretrainedFiles files) {
            return LoadTokenizerAsync(files, DiffusionModel.Vocab, DiffusionModel.Merges, DiffusionModel.TokenizerConfig);
        }

        internal static Task<ClipTokenizer> LoadTokenizer2Async(PretrainedFiles files) {
            return LoadTokenizerAsync(files, DiffusionModel.Vocab2, DiffusionModel.Merges2, DiffusionModel.TokenizerConfig2);
        }

        internal static Task<TextEncoder> LoadTextEncoderAsync(PretrainedFiles files, BackendType backend) {
            return TextEncoder.FromPretrainedAsync(files, DiffusionModel.TextEncoder, DiffusionModel.TextEncoderConfig, backend);
        }

        internal static Task<TextEncoder> LoadTextEncoder2Async(PretrainedFiles files, BackendType backend) {
            return TextEncoder.FromPretrainedAsync(files, DiffusionModel.TextEncoder2, DiffusionModel.TextEncoderConfig2, backend);
        }

        /// <summary>
        /// Loads the text encoder model of a diffusion model without waiting.
        /// </summary>
        internal static Model LoadTextEncoder(DiffusionModel model) {
            return PretrainedFiles.Complete(PretrainedFiles.Open(model).LoadModelAsync(DiffusionModel.TextEncoder));
        }

        /// <summary>
        /// Loads a diffusion pipeline from pretrained pipeline weights. Works on every platform:
        /// models that the project downloads at runtime are fetched on first use.
        /// </summary>
        /// <param name="model">The 'repo id' (for example `julienkay/sd-turbo`) of a pretrained pipeline.</param>
        public static Task<DiffusionPipeline> FromPretrainedAsync(
            DiffusionModel model,
            BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null,
            CancellationToken cancellationToken = default)
        {
            return LoadAsync(model, img2img: false, sync: false, backend, progress, cancellationToken);
        }

        /// <summary>
        /// Loads a diffusion pipeline without waiting. Works in the Editor, and in players for
        /// bundled or already downloaded models on Windows, macOS, Linux, and iOS.
        /// Elsewhere use <see cref="FromPretrainedAsync"/>.
        /// </summary>
        /// <param name="model">The 'repo id' (for example `julienkay/sd-turbo`) of a pretrained pipeline.</param>
        public static DiffusionPipeline FromPretrained(DiffusionModel model, BackendType backend = BackendType.GPUCompute) {
            return PretrainedFiles.Complete(LoadAsync(model, img2img: false, sync: true, backend, null, default));
        }

        /// <summary>
        /// Loads the img2img variant of a diffusion pipeline. The txt2img pipeline is available
        /// from it with <c>As&lt;ITxt2ImgPipeline&gt;()</c> without loading anything else.
        /// </summary>
        public static Task<DiffusionPipeline> FromPretrainedImg2ImgAsync(
            DiffusionModel model,
            BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null,
            CancellationToken cancellationToken = default)
        {
            return LoadAsync(model, img2img: true, sync: false, backend, progress, cancellationToken);
        }

        /// <summary>
        /// Loads the img2img variant of a diffusion pipeline without waiting, where
        /// <see cref="FromPretrained"/> can.
        /// </summary>
        public static DiffusionPipeline FromPretrainedImg2Img(DiffusionModel model, BackendType backend = BackendType.GPUCompute) {
            return PretrainedFiles.Complete(LoadAsync(model, img2img: true, sync: true, backend, null, default));
        }

        private static async Task<DiffusionPipeline> LoadAsync(DiffusionModel model, bool img2img, bool sync, BackendType backend, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            PretrainedFiles files = await OpenAsync(model, sync, progress, cancellationToken);
            return await LoadAsync(files, img2img, backend);
        }

        private static Task<PretrainedFiles> OpenAsync(DiffusionModel model, bool sync, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            return sync ? Task.FromResult(PretrainedFiles.Open(model)) : PretrainedFiles.OpenAsync(model, progress, cancellationToken);
        }

        internal static async Task<DiffusionPipeline> LoadAsync(PretrainedFiles files, bool img2img, BackendType backend) {
            PipelineConfig config = await LoadPipelineConfigAsync(files);
            return config.ClassName switch {
                "StableDiffusionPipeline" or "OnnxStableDiffusionPipeline" => img2img
                    ? await StableDiffusionImg2ImgPipeline.LoadAsync(files, config, backend)
                    : await StableDiffusionPipeline.LoadAsync(files, config, backend),
                "StableDiffusionXLPipeline" => img2img
                    ? await StableDiffusionXLImg2ImgPipeline.LoadAsync(files, config, backend)
                    : await StableDiffusionXLPipeline.LoadAsync(files, config, backend),
                "MarigoldPipeline" => await MarigoldDepthPipeline.LoadAsync(files, config, backend),
                _ => throw new NotImplementedException($"Unknown diffusion pipeline in config: {config.ClassName}"),
            };
        }

        /// <summary>
        /// Loads one pipeline type through <paramref name="load"/>, in sync or async mode.
        /// </summary>
        internal static async Task<T> LoadAsAsync<T>(DiffusionModel model, bool sync, BackendType backend, IProgress<DownloadProgress> progress, CancellationToken cancellationToken, Func<PretrainedFiles, PipelineConfig, BackendType, Task<T>> load) {
            PretrainedFiles files = await OpenAsync(model, sync, progress, cancellationToken);
            PipelineConfig config = await LoadPipelineConfigAsync(files);
            return await load(files, config, backend);
        }

        /// <summary>
        /// Disposes the components that were loaded when a later load fails.
        /// </summary>
        internal static async Task<T> DisposeOnFailure<T>(Func<Action<IDisposable>, Task<T>> load) {
            var loaded = new System.Collections.Generic.List<IDisposable>();
            try {
                return await load(loaded.Add);
            } catch {
                foreach (var component in loaded) {
                    component?.Dispose();
                }
                throw;
            }
        }
    }

    public partial class StableDiffusionPipeline {

        public static new Task<StableDiffusionPipeline> FromPretrainedAsync(DiffusionModel model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(model, false, backend, progress, cancellationToken, LoadAsync);
        }

        public static new StableDiffusionPipeline FromPretrained(DiffusionModel model, BackendType backend = BackendType.GPUCompute) {
            return PretrainedFiles.Complete(LoadAsAsync(model, true, backend, null, default, LoadAsync));
        }

        internal static Task<StableDiffusionPipeline> LoadAsync(PretrainedFiles files, PipelineConfig config, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var unet = await Unet.FromPretrainedAsync(files, backend); track(unet);
                return new StableDiffusionPipeline(vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend) {
                    ModelInfo = files.Model,
                    Config = config,
                };
            });
        }

        /// <summary>
        /// Create a txt2img pipeline reusing the components of the given pipeline.
        /// </summary>
        public StableDiffusionPipeline(DiffusionPipeline pipe) : base(pipe) {
            if (pipe is not StableDiffusionImg2ImgPipeline) {
                throw new InvalidOperationException($"Cannot create StableDiffusionPipeline from a {pipe.GetType().Name}.");
            }
        }
    }

    public partial class StableDiffusionImg2ImgPipeline {

        public static new Task<StableDiffusionImg2ImgPipeline> FromPretrainedAsync(DiffusionModel model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(model, false, backend, progress, cancellationToken, LoadAsync);
        }

        public static new StableDiffusionImg2ImgPipeline FromPretrained(DiffusionModel model, BackendType backend = BackendType.GPUCompute) {
            return PretrainedFiles.Complete(LoadAsAsync(model, true, backend, null, default, LoadAsync));
        }

        internal static Task<StableDiffusionImg2ImgPipeline> LoadAsync(PretrainedFiles files, PipelineConfig config, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeEncoder = await VaeEncoder.FromPretrainedAsync(files, backend); track(vaeEncoder);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var unet = await Unet.FromPretrainedAsync(files, backend); track(unet);
                return new StableDiffusionImg2ImgPipeline(vaeEncoder, vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend) {
                    ModelInfo = files.Model,
                    Config = config,
                };
            });
        }

        /// <summary>
        /// Create an img2img pipeline reusing the components of the given pipeline.
        /// Loads the VAE encoder without waiting.
        /// </summary>
        public StableDiffusionImg2ImgPipeline(DiffusionPipeline pipe) : base(pipe) {
            if (pipe is StableDiffusionPipeline) {
                VaeEncoder = PretrainedFiles.Complete(VaeEncoder.FromPretrainedAsync(PretrainedFiles.Open(pipe.ModelInfo), pipe._ops.BackendType));
            } else {
                throw new InvalidOperationException($"Cannot create StableDiffusionImg2ImgPipeline from a {pipe.GetType().Name}.");
            }
        }
    }

    public partial class StableDiffusionXLPipeline {

        public static new Task<StableDiffusionXLPipeline> FromPretrainedAsync(DiffusionModel model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(model, false, backend, progress, cancellationToken, LoadAsync);
        }

        public static new StableDiffusionXLPipeline FromPretrained(DiffusionModel model, BackendType backend = BackendType.GPUCompute) {
            return PretrainedFiles.Complete(LoadAsAsync(model, true, backend, null, default, LoadAsync));
        }

        internal static Task<StableDiffusionXLPipeline> LoadAsync(PretrainedFiles files, PipelineConfig config, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var tokenizer2 = await LoadTokenizer2Async(files);
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var textEncoder2 = await LoadTextEncoder2Async(files, backend); track(textEncoder2);
                var unet = await Unet.FromPretrainedAsync(files, backend); track(unet);
                return new StableDiffusionXLPipeline(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend) {
                    ModelInfo = files.Model,
                    Config = config,
                };
            });
        }

        /// <summary>
        /// Create an SDXL txt2img pipeline reusing the components of the given pipeline.
        /// </summary>
        public StableDiffusionXLPipeline(DiffusionPipeline pipe) : base(pipe) {
            if (pipe is StableDiffusionXLImg2ImgPipeline xl) {
                Tokenizer2 = xl.Tokenizer2;
                TextEncoder2 = xl.TextEncoder2;
                Encoders = xl.Encoders;
            } else {
                throw new InvalidOperationException($"Cannot create StableDiffusionXLPipeline from a {pipe.GetType().Name}.");
            }
        }
    }

    public partial class StableDiffusionXLImg2ImgPipeline {

        public static new Task<StableDiffusionXLImg2ImgPipeline> FromPretrainedAsync(DiffusionModel model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(model, false, backend, progress, cancellationToken, LoadAsync);
        }

        public static new StableDiffusionXLImg2ImgPipeline FromPretrained(DiffusionModel model, BackendType backend = BackendType.GPUCompute) {
            return PretrainedFiles.Complete(LoadAsAsync(model, true, backend, null, default, LoadAsync));
        }

        internal static Task<StableDiffusionXLImg2ImgPipeline> LoadAsync(PretrainedFiles files, PipelineConfig config, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var tokenizer2 = await LoadTokenizer2Async(files);
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeEncoder = await VaeEncoder.FromPretrainedAsync(files, backend); track(vaeEncoder);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var textEncoder2 = await LoadTextEncoder2Async(files, backend); track(textEncoder2);
                var unet = await Unet.FromPretrainedAsync(files, backend); track(unet);
                return new StableDiffusionXLImg2ImgPipeline(vaeEncoder, vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend) {
                    ModelInfo = files.Model,
                    Config = config,
                };
            });
        }

        /// <summary>
        /// Create an SDXL img2img pipeline reusing the components of the given pipeline.
        /// Loads the VAE encoder without waiting.
        /// </summary>
        public StableDiffusionXLImg2ImgPipeline(DiffusionPipeline pipe) : base(pipe) {
            ModelInfo = pipe.ModelInfo;
            Config = pipe.Config;

            if (pipe is StableDiffusionXLPipeline xl) {
                VaeEncoder = PretrainedFiles.Complete(VaeEncoder.FromPretrainedAsync(PretrainedFiles.Open(pipe.ModelInfo), pipe._ops.BackendType));
                Tokenizer2 = xl.Tokenizer2;
                TextEncoder2 = xl.TextEncoder2;
                Encoders = xl.Encoders;
            } else {
                throw new InvalidOperationException($"Cannot create StableDiffusionXLImg2ImgPipeline from a {pipe.GetType().Name}.");
            }
        }
    }

    public partial class MarigoldDepthPipeline {

        public static new Task<MarigoldDepthPipeline> FromPretrainedAsync(DiffusionModel model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(model, false, backend, progress, cancellationToken, LoadAsync);
        }

        public static new MarigoldDepthPipeline FromPretrained(DiffusionModel model, BackendType backend = BackendType.GPUCompute) {
            return PretrainedFiles.Complete(LoadAsAsync(model, true, backend, null, default, LoadAsync));
        }

        internal static Task<MarigoldDepthPipeline> LoadAsync(PretrainedFiles files, PipelineConfig config, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeEncoder = await VaeEncoder.FromPretrainedAsync(files, backend); track(vaeEncoder);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var unet = await Unet.FromPretrainedAsync(files, backend); track(unet);
                return new MarigoldDepthPipeline(vaeEncoder, vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend) {
                    ModelInfo = files.Model,
                    Config = config,
                };
            });
        }
    }
}
