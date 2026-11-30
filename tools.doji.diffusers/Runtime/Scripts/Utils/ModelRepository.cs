using Doji.AI.ModelHub;
using Doji.Downloads;
using Newtonsoft.Json;
using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// One diffusion model repository, read through AI Model Hub: its configs, tokenizer files and models.
    /// One code path serves the async and the sync API: in sync mode every
    /// task it returns is already complete.
    /// </summary>
    internal sealed class ModelRepository {

        private readonly PretrainedRepository _repo;
        private readonly bool _sync;
        private readonly IProgress<DownloadProgress> _progress;
        private readonly CancellationToken _cancellationToken;

        public string ModelId { get; }

        private ModelRepository(string modelId, PretrainedRepository repo, bool sync, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            ModelId = modelId;
            _repo = repo;
            _sync = sync;
            _progress = progress;
            _cancellationToken = cancellationToken;
        }

        /// <summary>
        /// Opens a model for loading without waiting. Works in the Editor and for bundled
        /// or already downloaded models on Windows, macOS, Linux, and iOS.
        /// </summary>
        /// <param name="modelId">A Hugging Face repository id, or the path of a folder on this device.</param>
        /// <param name="request">The files the load reads. In the Editor, AI Model Hub asks once to add or download the
        /// ones the project lacks, and this call fails until they are here. Null for no check before the load.</param>
        public static ModelRepository Open(string modelId, HubRequest request = null) {
            if (modelId == null) {
                throw new ArgumentNullException(nameof(modelId));
            }
            if (request != null && !IsFolder(modelId)) {
                Hub.EnsureAvailable(request);
            }
            return new ModelRepository(modelId, Hub.FromPretrained(modelId), true, null, default);
        }

        /// <summary>
        /// Opens a model for loading. Works on every platform.
        /// </summary>
        /// <param name="request">The files the load reads. In the Editor, AI Model Hub asks once to add or download the
        /// ones the project lacks, and this call waits for them. In players, it downloads the files that download on
        /// first use. Null for no check before the load.</param>
        public static async Task<ModelRepository> OpenAsync(string modelId, HubRequest request, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            if (modelId == null) {
                throw new ArgumentNullException(nameof(modelId));
            }
            if (request != null && !IsFolder(modelId)) {
                await Hub.EnsureAvailableAsync(new[] { request }, progress, cancellationToken);
            }
            return new ModelRepository(modelId, await Hub.FromPretrainedAsync(modelId), false, progress, cancellationToken);
        }

        /// <summary>
        /// A folder on this device, which AI Model Hub reads as it is, without a manifest.
        /// </summary>
        internal static bool IsFolder(string modelId) => Path.IsPathRooted(modelId) || Directory.Exists(modelId);

        /// <summary>
        /// Whether the project includes this file of the model.
        /// </summary>
        public bool Has(string repoPath) => _repo.HasFile(repoPath);

        /// <summary>
        /// The model file of a pipeline part, for example <c>unet</c>: <c>{part}/model.sentis</c>, which loads as it is,
        /// or <c>{part}/model.onnx</c>, which AI Model Hub converts. The .sentis file wins when the project has both.
        /// </summary>
        public string GetModelPath(string part) => GetModelPath(ModelId, part, Has);

        internal static string GetModelPath(string modelId, string part, Func<string, bool> has) {
            string sentis = $"{part}/model.sentis";
            if (has(sentis)) {
                return sentis;
            }
            string onnx = $"{part}/model.onnx";
            if (has(onnx)) {
                return onnx;
            }
            throw new FileNotFoundException(
                $"The diffusion model '{modelId}' has no {sentis} or {onnx} in this project. " +
                $"Select one of them in Window > AI Model Hub.", onnx);
        }

        /// <summary>
        /// Whether the project has the ONNX or <c>.sentis</c> model of a part (<see cref="GetModelPath(string)"/>).
        /// </summary>
        public bool HasModel(string part) => Has($"{part}/model.sentis") || Has($"{part}/model.onnx");

        /// <summary>
        /// The weights file names of a part in diffusers' own format, in the order a load prefers them: the float16
        /// variant first, because the weights become float16 on the device anyway and the file is half the size.
        /// </summary>
        private static readonly string[] SafetensorsNames = {
            "diffusion_pytorch_model.fp16.safetensors", "model.fp16.safetensors",
            "diffusion_pytorch_model.safetensors", "model.safetensors",
        };

        /// <summary>
        /// The <c>.safetensors</c> weights of a part of a repository in diffusers' own format, for example
        /// <c>unet/diffusion_pytorch_model.safetensors</c>, or null when it has none. A null
        /// <paramref name="part"/> looks in the root of the repository, as for a ControlNet.
        /// </summary>
        internal static string GetSafetensorsPath(string part, Func<string, bool> has) {
            string folder = part == null ? "" : part + "/";
            foreach (string name in SafetensorsNames) {
                if (has(folder + name)) {
                    return folder + name;
                }
            }
            return null;
        }

        /// <summary>
        /// The local path of the <c>.safetensors</c> weights of a part (<see cref="GetSafetensorsPath"/>).
        /// </summary>
        public Task<string> GetSafetensorsFileAsync(string part) {
            string path = GetSafetensorsPath(part, Has) ?? throw new FileNotFoundException(
                $"The diffusion model '{ModelId}' has no ONNX, .sentis or .safetensors model of '{part ?? "the model"}' in this project. " +
                $"Select one in Window > AI Model Hub.");
            return GetFilePathAsync(path);
        }

        public Task<string> ReadTextAsync(string repoPath) {
            return _sync
                ? Task.FromResult(_repo.ReadText(repoPath))
                : _repo.ReadTextAsync(repoPath, _progress, _cancellationToken);
        }

        public async Task<T> ReadJsonAsync<T>(string repoPath) {
            return JsonConvert.DeserializeObject<T>(await ReadTextAsync(repoPath));
        }

        /// <summary>
        /// Reads a json file the model may not have, for example <c>unet/config.json</c>,
        /// which older ONNX exports leave out. Returns the default value when it is missing.
        /// </summary>
        public async Task<T> ReadOptionalJsonAsync<T>(string repoPath) {
            return Has(repoPath) ? await ReadJsonAsync<T>(repoPath) : default;
        }

        public Task<Model> LoadModelAsync(string repoPath) {
            _cancellationToken.ThrowIfCancellationRequested();
            return _sync
                ? Task.FromResult(_repo.LoadModel(repoPath))
                : _repo.LoadModelAsync(repoPath, _progress, _cancellationToken);
        }

        /// <summary>
        /// Opens a model whose weights stay in its file until a worker needs them, so they are not in RAM.
        /// </summary>
        public Task<ModelFile> OpenModelAsync(string repoPath) {
            _cancellationToken.ThrowIfCancellationRequested();
            return _sync
                ? Task.FromResult(_repo.OpenModel(repoPath))
                : _repo.OpenModelAsync(repoPath, _progress, _cancellationToken);
        }

        /// <summary>
        /// The local path of a file that the package reads itself, for example a GGUF file, downloaded first when needed.
        /// </summary>
        public Task<string> GetFilePathAsync(string repoPath) {
            _cancellationToken.ThrowIfCancellationRequested();
            return _sync
                ? Task.FromResult(_repo.GetFilePath(repoPath))
                : _repo.GetFilePathAsync(repoPath, _progress, _cancellationToken);
        }
    }
}
