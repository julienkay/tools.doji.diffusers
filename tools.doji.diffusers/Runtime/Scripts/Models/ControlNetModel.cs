using Doji.AI.ModelHub;
using Doji.Downloads;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// diffusers' <c>ControlNetModel</c>: guides the UNet with a conditioning image, for example edges or a depth map.
    /// It runs on its weights in diffusers' own format (<c>diffusion_pytorch_model.safetensors</c>), for example
    /// <c>diffusers/controlnet-canny-sdxl-1.0</c>. Pass it to <see cref="StableDiffusionXLControlNetPipeline"/>.
    /// </summary>
    public class ControlNetModel : ModelRunner, IModel<ControlNetConfig> {

        public ControlNetConfig Config { get; }

        /// <summary>The number of residuals for the down blocks of the UNet.</summary>
        internal int DownResidualCount { get; }

        private readonly Tensor<float>[] _down;

        /// <summary>
        /// A model whose weights stay in <paramref name="file"/> until its worker needs them. It disposes the file.
        /// </summary>
        public ControlNetModel(ModelFile file, ControlNetConfig config, BackendType backend = BackendType.GPUCompute)
            : base(file, backend, layersPerFrame: 300) {
            Config = config ?? throw new ArgumentNullException(nameof(config));
            DownResidualCount = UnetGraph.SkipCount(config);
            _down = new Tensor<float>[DownResidualCount];
        }

        /// <summary>
        /// Runs the ControlNet. The residuals belong to the model: its next run overwrites them. They are not yet
        /// scaled by the conditioning scale.
        /// </summary>
        public async Task<(Tensor<float>[] Down, Tensor<float> Mid)> ExecuteAsync(
            Tensor<float> sample,
            Tensor timestep,
            Tensor<float> encoderHiddenStates,
            Tensor<float> controlnetCond,
            Tensor textEmbeds = null,
            Tensor timeIds = null,
            bool sync = false)
        {
            SetInput("sample", sample);
            SetInput("timestep", timestep);
            SetInput("encoder_hidden_states", encoderHiddenStates);
            SetInput("controlnet_cond", controlnetCond);
            if (textEmbeds != null) {
                SetInput("text_embeds", textEmbeds);
            }
            if (timeIds != null) {
                SetInput("time_ids", timeIds);
            }
            await RunAsync(sync);
            for (int i = 0; i < _down.Length; i++) {
                _down[i] = Worker.PeekOutput($"down_block_res_sample_{i}") as Tensor<float>;
            }
            return (_down, Worker.PeekOutput("mid_block_res_sample") as Tensor<float>);
        }

        /// <summary>
        /// Loads a ControlNet in diffusers' own format: <c>config.json</c> and <c>diffusion_pytorch_model.safetensors</c>
        /// (the <c>fp16</c> variant when the repository has it) in the root of the repository. Without waiting: works in
        /// the Editor and for bundled or already downloaded models on Windows, macOS, Linux, and iOS.
        /// </summary>
        /// <param name="modelId">A Hugging Face repository id, for example <c>diffusers/controlnet-canny-sdxl-1.0</c>,
        /// or the path of a folder on this device.</param>
        public static ControlNetModel FromPretrained(string modelId, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadAsync(modelId, true, backend, null, default));
        }

        /// <inheritdoc cref="FromPretrained"/>
        /// <remarks>Works on every platform except the Web.</remarks>
        public static Task<ControlNetModel> FromPretrainedAsync(string modelId, BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadAsync(modelId, false, backend, progress, cancellationToken);
        }

        private static async Task<ControlNetModel> LoadAsync(string modelId, bool sync, BackendType backend,
            IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            var request = HubRequest.Select(modelId, preview => Task.FromResult<IReadOnlyList<string>>(Files(preview.Files, null)));
            var files = await DiffusionPipeline.OpenAsync(modelId, request, sync, progress, cancellationToken);
            return await FromPretrainedAsync(files, null, backend);
        }

        /// <summary>The files of a ControlNet in the folder <paramref name="part"/>, or in the root for null.</summary>
        internal static IReadOnlyList<string> Files(IReadOnlyList<string> files, string part) {
            string folder = part == null ? "" : part + "/";
            var all = new HashSet<string>(files, StringComparer.Ordinal);
            return new[] { folder + "config.json", ModelRepository.GetSafetensorsPath(part, all.Contains) }.Where(f => f != null).ToList();
        }

        /// <summary>Loads the ControlNet in the folder <paramref name="part"/> of a repository, or in its root for null.</summary>
        internal static async Task<ControlNetModel> FromPretrainedAsync(ModelRepository files, string part, BackendType backend) {
            var config = await files.ReadJsonAsync<ControlNetConfig>(part == null ? "config.json" : $"{part}/config.json");
            string path = await files.GetSafetensorsFileAsync(part);
            return new ControlNetModel(DiffusersWeights.ControlNet(path, config), config, backend);
        }
    }
}
