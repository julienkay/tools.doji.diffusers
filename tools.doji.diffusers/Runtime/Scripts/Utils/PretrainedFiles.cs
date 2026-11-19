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
    /// The files of one diffusion model, read through AI Model Hub.
    /// One code path serves the async and the sync API: in sync mode every
    /// task it returns is already complete.
    /// </summary>
    internal sealed class PretrainedFiles {

        private readonly PretrainedRepository _repo;
        private readonly bool _sync;
        private readonly IProgress<DownloadProgress> _progress;
        private readonly CancellationToken _cancellationToken;

        public DiffusionModel Model { get; }

        private PretrainedFiles(DiffusionModel model, PretrainedRepository repo, bool sync, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            Model = model;
            _repo = repo;
            _sync = sync;
            _progress = progress;
            _cancellationToken = cancellationToken;
        }

        /// <summary>
        /// Opens a model for loading without waiting. Works in the Editor and for bundled
        /// or already downloaded models on Windows, macOS, Linux, and iOS.
        /// </summary>
        public static PretrainedFiles Open(DiffusionModel model) {
            if (model == null) {
                throw new ArgumentNullException(nameof(model));
            }
            try {
                return new PretrainedFiles(model, Hub.FromPretrained(model.ModelId), true, null, default);
            } catch (FileNotFoundException e) {
                throw NotDeclared(model, e);
            }
        }

        /// <summary>
        /// Opens a model for loading. Works on every platform.
        /// </summary>
        public static async Task<PretrainedFiles> OpenAsync(DiffusionModel model, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            if (model == null) {
                throw new ArgumentNullException(nameof(model));
            }
            try {
                return new PretrainedFiles(model, await Hub.FromPretrainedAsync(model.ModelId), false, progress, cancellationToken);
            } catch (FileNotFoundException e) {
                throw NotDeclared(model, e);
            }
        }

        /// <summary>
        /// Whether the project includes this file of the model.
        /// </summary>
        public bool Has(string repoPath) => _repo.HasFile(repoPath);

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
        /// Runs a load that was started in sync mode and returns its result.
        /// </summary>
        public static T Complete<T>(Task<T> task) {
            if (!task.IsCompleted) {
                throw new InvalidOperationException("A synchronous load had to wait. Use the async FromPretrainedAsync methods instead.");
            }
            return task.GetAwaiter().GetResult();
        }

        private static Exception NotDeclared(DiffusionModel model, Exception inner) {
            return new FileNotFoundException(
                $"{DiffusionModel.PackageId} could not find the diffusion model '{model.ModelId}'. " +
                $"Add it to a model-hub-manifest.json (for example the project manifest in Project Settings > Doji > AI > AI Model Hub) " +
                $"and download it in Window > AI Model Hub. Review the model's license at {model.Url}. {inner.Message}",
                inner);
        }
    }
}
