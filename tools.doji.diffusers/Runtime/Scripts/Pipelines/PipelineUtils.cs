using Doji.AI.ModelHub;
using Doji.AI.Transformers;
using Doji.Downloads;
using System;
using System.Linq;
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
                    _ => throw new NotSupportedException($"{pipe.GetType().Name} cannot be converted to {typeof(T).Name}.")
                };
            } else if (typeof(T) == typeof(IImg2ImgPipeline)) {
                return pipe switch {
                    StableDiffusionPipeline => (T)(new StableDiffusionImg2ImgPipeline(pipe) as IImg2ImgPipeline),
                    StableDiffusionXLPipeline => (T)(new StableDiffusionXLImg2ImgPipeline(pipe) as IImg2ImgPipeline),
                    _ => throw new NotSupportedException($"{pipe.GetType().Name} cannot be converted to {typeof(T).Name}.")
                };
            } else {
                throw new ArgumentException($"Unknown pipeline interface {typeof(T).Name}");
            }
        }
    }

    /// <summary>
    /// Loading of pretrained pipelines. All model files come from AI Model Hub (<c>tools.doji.model-hub</c>).
    /// In the Editor, a load of files the project lacks opens its load prompt, which adds them to the project
    /// manifest and downloads them.
    /// </summary>
    public partial class DiffusionPipeline {

        internal static Task<PipelineConfig> LoadPipelineConfigAsync(ModelRepository files) {
            return files.ReadJsonAsync<PipelineConfig>("model_index.json");
        }

        /// <summary>
        /// Loads the CLIP tokenizer in the folder <paramref name="part"/>, for example <c>tokenizer_2</c>.
        /// </summary>
        internal static async Task<CLIPTokenizer> LoadTokenizerAsync(ModelRepository files, string part = "tokenizer") {
            var config = TokenizerConfig.Deserialize(await files.ReadTextAsync($"{part}/tokenizer_config.json"));
            if (files.Has($"{part}/tokenizer.json")) {
                return CLIPTokenizer.FromTokenizerJson(await files.ReadTextAsync($"{part}/tokenizer.json"), config);
            }
            return new CLIPTokenizer(await files.ReadTextAsync($"{part}/vocab.json"), await files.ReadTextAsync($"{part}/merges.txt"), config);
        }

        internal static Task<TextEncoder> LoadTextEncoderAsync(ModelRepository files, BackendType backend, string part = "text_encoder") {
            return TextEncoder.FromPretrainedAsync(files, part, backend);
        }

        /// <summary>
        /// Loads a diffusion pipeline from pretrained pipeline weights. Works on every platform:
        /// models that the project downloads at runtime are fetched on first use.
        /// </summary>
        /// <param name="model">The 'repo id' (for example `julienkay/sd-turbo`) of a pretrained pipeline.</param>
        public static Task<DiffusionPipeline> FromPretrainedAsync(
            string model,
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
        public static DiffusionPipeline FromPretrained(string model, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadAsync(model, img2img: false, sync: true, backend, null, default));
        }

        /// <summary>
        /// Loads the img2img variant of a diffusion pipeline. The txt2img pipeline is available
        /// from it with <c>As&lt;ITxt2ImgPipeline&gt;()</c> without loading anything else.
        /// </summary>
        public static Task<DiffusionPipeline> FromPretrainedImg2ImgAsync(
            string model,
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
        public static DiffusionPipeline FromPretrainedImg2Img(string model, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadAsync(model, img2img: true, sync: true, backend, null, default));
        }

        private static async Task<DiffusionPipeline> LoadAsync(string model, bool img2img, bool sync, BackendType backend, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            ModelRepository files = await OpenAsync(model, PipelineFiles.Request(model, img2img), sync, progress, cancellationToken);
            return await LoadAsync(files, img2img, backend);
        }

        /// <summary>
        /// Opens <paramref name="model"/> after AI Model Hub made the files of <paramref name="request"/> available.
        /// </summary>
        internal static Task<ModelRepository> OpenAsync(string model, HubRequest request, bool sync, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            return sync ? Task.FromResult(ModelRepository.Open(model, request)) : ModelRepository.OpenAsync(model, request, progress, cancellationToken);
        }

        /// <summary>
        /// Opens the repository of each request after AI Model Hub made the files of all of them available, with one
        /// prompt in the Editor.
        /// </summary>
        internal static async Task<ModelRepository[]> OpenAllAsync(bool sync, IProgress<DownloadProgress> progress, CancellationToken cancellationToken, params HubRequest[] requests) {
            var declared = requests.Where(r => !ModelRepository.IsFolder(r.RepoId)).ToArray();
            if (sync) {
                Hub.EnsureAvailable(declared);
            } else {
                await Hub.EnsureAvailableAsync(declared, progress, cancellationToken);
            }
            var repos = new ModelRepository[requests.Length];
            for (int i = 0; i < requests.Length; i++) {
                repos[i] = await OpenAsync(requests[i].RepoId, null, sync, progress, cancellationToken);
            }
            return repos;
        }

        internal static async Task<DiffusionPipeline> LoadAsync(ModelRepository files, bool img2img, BackendType backend) {
            PipelineConfig config = await LoadPipelineConfigAsync(files);
            return config.ClassName switch {
                "StableDiffusionPipeline" or "OnnxStableDiffusionPipeline" => img2img
                    ? await StableDiffusionImg2ImgPipeline.LoadAsync(files, config, backend)
                    : await StableDiffusionPipeline.LoadAsync(files, config, backend),
                "StableDiffusionXLPipeline" => img2img
                    ? await StableDiffusionXLImg2ImgPipeline.LoadAsync(files, config, backend)
                    : await StableDiffusionXLPipeline.LoadAsync(files, config, backend),
                "StableDiffusionXLControlNetPipeline" => await StableDiffusionXLControlNetPipeline.LoadAsync(files, config, null, backend),
                "MarigoldDepthPipeline" or "MarigoldPipeline" => await MarigoldDepthPipeline.LoadAsync(files, config, backend),
                "Flux2KleinPipeline" => await Flux2KleinPipeline.LoadAsync(files, config, backend),
                _ => throw new NotSupportedException($"Unknown diffusion pipeline in config: {config.ClassName}"),
            };
        }

        /// <summary>
        /// Loads one pipeline type through <paramref name="load"/>, in sync or async mode.
        /// </summary>
        internal static async Task<T> LoadAsAsync<T>(HubRequest request, bool sync, BackendType backend, IProgress<DownloadProgress> progress, CancellationToken cancellationToken, Func<ModelRepository, PipelineConfig, BackendType, Task<T>> load) {
            ModelRepository files = await OpenAsync(request.RepoId, request, sync, progress, cancellationToken);
            PipelineConfig config = await LoadPipelineConfigAsync(files);
            return await load(files, config, backend);
        }

        /// <summary>
        /// Loads the VAE encoder of the model of <paramref name="pipe"/> without waiting.
        /// </summary>
        private protected static VaeEncoder LoadVaeEncoder(DiffusionPipeline pipe) {
            return SyncTask.Run(VaeEncoder.FromPretrainedAsync(ModelRepository.Open(pipe.ModelId), pipe._ops.BackendType));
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

        public static new Task<StableDiffusionPipeline> FromPretrainedAsync(string model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(PipelineFiles.Request(model, img2img: false), false, backend, progress, cancellationToken, LoadAsync);
        }

        public static new StableDiffusionPipeline FromPretrained(string model, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadAsAsync(PipelineFiles.Request(model, img2img: false), true, backend, null, default, LoadAsync));
        }

        internal static Task<StableDiffusionPipeline> LoadAsync(ModelRepository files, PipelineConfig config, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var unet = await Unet.FromPretrainedAsync(files, backend); track(unet);
                return new StableDiffusionPipeline(vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend) {
                    ModelId = files.ModelId,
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

        public static new Task<StableDiffusionImg2ImgPipeline> FromPretrainedAsync(string model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(PipelineFiles.Request(model, img2img: true), false, backend, progress, cancellationToken, LoadAsync);
        }

        public static new StableDiffusionImg2ImgPipeline FromPretrained(string model, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadAsAsync(PipelineFiles.Request(model, img2img: true), true, backend, null, default, LoadAsync));
        }

        internal static Task<StableDiffusionImg2ImgPipeline> LoadAsync(ModelRepository files, PipelineConfig config, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeEncoder = await VaeEncoder.FromPretrainedAsync(files, backend); track(vaeEncoder);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var unet = await Unet.FromPretrainedAsync(files, backend); track(unet);
                return new StableDiffusionImg2ImgPipeline(vaeEncoder, vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend) {
                    ModelId = files.ModelId,
                    Config = config,
                };
            });
        }

        /// <summary>
        /// Create an img2img pipeline reusing the components of the given pipeline.
        /// Loads the VAE encoder without waiting.
        /// </summary>
        public StableDiffusionImg2ImgPipeline(DiffusionPipeline pipe) : base(pipe) {
            if (pipe is not StableDiffusionPipeline) {
                throw new InvalidOperationException($"Cannot create StableDiffusionImg2ImgPipeline from a {pipe.GetType().Name}.");
            }
            VaeEncoder = LoadVaeEncoder(pipe);
        }
    }

    public partial class StableDiffusionXLPipeline {

        public static new Task<StableDiffusionXLPipeline> FromPretrainedAsync(string model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(PipelineFiles.Request(model, img2img: false), false, backend, progress, cancellationToken, LoadAsync);
        }

        public static new StableDiffusionXLPipeline FromPretrained(string model, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadAsAsync(PipelineFiles.Request(model, img2img: false), true, backend, null, default, LoadAsync));
        }

        internal static Task<StableDiffusionXLPipeline> LoadAsync(ModelRepository files, PipelineConfig config, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var tokenizer2 = await LoadTokenizerAsync(files, "tokenizer_2");
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var textEncoder2 = await LoadTextEncoderAsync(files, backend, "text_encoder_2"); track(textEncoder2);
                var unet = await Unet.FromPretrainedAsync(files, backend); track(unet);
                return new StableDiffusionXLPipeline(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend) {
                    ModelId = files.ModelId,
                    Config = config,
                };
            });
        }

        /// <summary>
        /// Create an SDXL txt2img pipeline reusing the components of the given pipeline.
        /// </summary>
        public StableDiffusionXLPipeline(DiffusionPipeline pipe) : base(pipe as StableDiffusionXLImg2ImgPipeline
            ?? throw new InvalidOperationException($"Cannot create StableDiffusionXLPipeline from a {pipe.GetType().Name}.")) { }
    }

    public partial class StableDiffusionXLControlNetPipeline {

        /// <summary>
        /// Loads an SDXL pipeline in diffusers' own format (<c>.safetensors</c>) with <paramref name="controlnet"/>, as
        /// diffusers' <c>StableDiffusionXLControlNetPipeline.from_pretrained</c> does. Without a ControlNet, it loads the
        /// <c>controlnet</c> folder of the repository. Works on every platform except the Web.
        /// </summary>
        /// <param name="model">A diffusers repository, for example <c>stabilityai/stable-diffusion-xl-base-1.0</c>. Its UNet
        /// must be <c>unet/diffusion_pytorch_model.safetensors</c>: an ONNX UNet cannot take the residuals of a ControlNet.</param>
        /// <param name="controlnet">The ControlNet, for example <c>ControlNetModel.FromPretrained("diffusers/controlnet-canny-sdxl-1.0")</c>.
        /// The pipeline disposes it.</param>
        public static Task<StableDiffusionXLControlNetPipeline> FromPretrainedAsync(string model, ControlNetModel controlnet = null,
            BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(Request(model, controlnet), false, backend, progress, cancellationToken, (files, config, b) => LoadAsync(files, config, controlnet, b));
        }

        /// <inheritdoc cref="FromPretrainedAsync"/>
        /// <remarks>Without waiting: works in the Editor and for bundled or already downloaded models on Windows, macOS,
        /// Linux, and iOS.</remarks>
        public static StableDiffusionXLControlNetPipeline FromPretrained(string model, ControlNetModel controlnet = null, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadAsAsync(Request(model, controlnet), true, backend, null, default, (files, config, b) => LoadAsync(files, config, controlnet, b)));
        }

        /// <summary>
        /// Loads an SDXL checkpoint in one <c>.safetensors</c> file with the tensor names of Stability AI (see
        /// <see cref="StableDiffusionXLPipeline.FromSingleFile"/>) with <paramref name="controlnet"/>, as diffusers'
        /// <c>StableDiffusionXLControlNetPipeline.from_single_file</c> does. Without waiting: works in the Editor and for
        /// bundled or already downloaded models on Windows, macOS, Linux, and iOS.
        /// </summary>
        /// <param name="modelId">The repository of the file, declared in a model-hub-manifest.json.</param>
        /// <param name="file">The <c>.safetensors</c> file in the repository.</param>
        /// <param name="controlnet">The ControlNet. The pipeline disposes it.</param>
        /// <param name="config">The diffusers repository of the configs. Only its json and txt files are read.</param>
        public static StableDiffusionXLControlNetPipeline FromSingleFile(string modelId, string file, ControlNetModel controlnet,
            string config = StableDiffusionXLPipeline.DefaultSingleFileConfig, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadSingleFileAsync(modelId, file, controlnet, config, true, backend, null, default));
        }

        /// <inheritdoc cref="FromSingleFile"/>
        /// <remarks>Works on every platform except the Web.</remarks>
        public static Task<StableDiffusionXLControlNetPipeline> FromSingleFileAsync(string modelId, string file, ControlNetModel controlnet,
            string config = StableDiffusionXLPipeline.DefaultSingleFileConfig, BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadSingleFileAsync(modelId, file, controlnet, config, false, backend, progress, cancellationToken);
        }

        private static Task<StableDiffusionXLControlNetPipeline> LoadSingleFileAsync(string modelId, string file, ControlNetModel controlnet,
            string config, bool sync, BackendType backend, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            if (controlnet == null) {
                throw new ArgumentNullException(nameof(controlnet));
            }
            return StableDiffusionXLPipeline.LoadSingleFileAsync(modelId, file, config, sync, backend, progress, cancellationToken, controlnetResiduals: true,
                (p, vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2) =>
                    new StableDiffusionXLControlNetPipeline(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, controlnet, backend) {
                        ModelId = modelId,
                        Config = p,
                    });
        }

        private static HubRequest Request(string model, ControlNetModel controlnet) {
            return controlnet != null ? PipelineFiles.Request(model, img2img: false, "controlnet") : PipelineFiles.Request(model, img2img: false);
        }

        internal static Task<StableDiffusionXLControlNetPipeline> LoadAsync(ModelRepository files, PipelineConfig config, ControlNetModel controlnet, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var tokenizer2 = await LoadTokenizerAsync(files, "tokenizer_2");
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var textEncoder2 = await LoadTextEncoderAsync(files, backend, "text_encoder_2"); track(textEncoder2);
                var unet = await Unet.FromPretrainedAsync(files, backend, controlnetResiduals: true); track(unet);
                if (controlnet == null) {
                    controlnet = await ControlNetModel.FromPretrainedAsync(files, "controlnet", backend); track(controlnet);
                }
                return new StableDiffusionXLControlNetPipeline(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, controlnet, backend) {
                    ModelId = files.ModelId,
                    Config = config,
                };
            });
        }
    }

    public partial class StableDiffusionXLImg2ImgPipeline {

        public static new Task<StableDiffusionXLImg2ImgPipeline> FromPretrainedAsync(string model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(PipelineFiles.Request(model, img2img: true), false, backend, progress, cancellationToken, LoadAsync);
        }

        public static new StableDiffusionXLImg2ImgPipeline FromPretrained(string model, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadAsAsync(PipelineFiles.Request(model, img2img: true), true, backend, null, default, LoadAsync));
        }

        internal static Task<StableDiffusionXLImg2ImgPipeline> LoadAsync(ModelRepository files, PipelineConfig config, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var tokenizer2 = await LoadTokenizerAsync(files, "tokenizer_2");
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeEncoder = await VaeEncoder.FromPretrainedAsync(files, backend); track(vaeEncoder);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var textEncoder2 = await LoadTextEncoderAsync(files, backend, "text_encoder_2"); track(textEncoder2);
                var unet = await Unet.FromPretrainedAsync(files, backend); track(unet);
                return new StableDiffusionXLImg2ImgPipeline(vaeEncoder, vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend) {
                    ModelId = files.ModelId,
                    Config = config,
                };
            });
        }

        /// <summary>
        /// Create an SDXL img2img pipeline reusing the components of the given pipeline.
        /// Loads the VAE encoder without waiting.
        /// </summary>
        public StableDiffusionXLImg2ImgPipeline(DiffusionPipeline pipe) : base(pipe as StableDiffusionXLPipeline
            ?? throw new InvalidOperationException($"Cannot create StableDiffusionXLImg2ImgPipeline from a {pipe.GetType().Name}.")) {
            VaeEncoder = LoadVaeEncoder(pipe);
        }
    }

    public partial class MarigoldDepthPipeline {

        public static new Task<MarigoldDepthPipeline> FromPretrainedAsync(string model, BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsAsync(PipelineFiles.Request(model, img2img: false), false, backend, progress, cancellationToken, LoadAsync);
        }

        public static new MarigoldDepthPipeline FromPretrained(string model, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadAsAsync(PipelineFiles.Request(model, img2img: false), true, backend, null, default, LoadAsync));
        }

        internal static Task<MarigoldDepthPipeline> LoadAsync(ModelRepository files, PipelineConfig config, BackendType backend) {
            return DisposeOnFailure(async track => {
                var tokenizer = await LoadTokenizerAsync(files);
                var scheduler = await Scheduler.FromPretrainedAsync(files, backend); track(scheduler);
                var vaeEncoder = await VaeEncoder.FromPretrainedAsync(files, backend); track(vaeEncoder);
                var vaeDecoder = await VaeDecoder.FromPretrainedAsync(files, backend); track(vaeDecoder);
                var textEncoder = await LoadTextEncoderAsync(files, backend); track(textEncoder);
                var unet = await Unet.FromPretrainedAsync(files, backend); track(unet);
                return new MarigoldDepthPipeline(vaeEncoder, vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend) {
                    ModelId = files.ModelId,
                    Config = config,
                };
            });
        }
    }
}
