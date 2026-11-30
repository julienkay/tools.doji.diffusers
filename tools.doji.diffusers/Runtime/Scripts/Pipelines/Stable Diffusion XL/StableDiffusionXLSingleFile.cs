using Doji.AI.ModelHub;
using Doji.Downloads;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    public partial class StableDiffusionXLPipeline {

        /// <summary>The diffusers repository whose configs and tokenizers <see cref="FromSingleFile"/> reads by default.</summary>
        public const string DefaultSingleFileConfig = "stabilityai/stable-diffusion-xl-base-1.0";

        /// <summary>
        /// Loads an SDXL checkpoint in one <c>.safetensors</c> file with the tensor names of Stability AI, for example
        /// <c>Juggernaut-XI-byRunDiffusion.safetensors</c> of <c>RunDiffusion/Juggernaut-XI-v11</c>, as diffusers'
        /// <c>StableDiffusionXLPipeline.from_single_file</c> does. The file has the weights of the UNet, the VAE and both
        /// text encoders; the configs, the tokenizers and the scheduler come from the diffusers repository
        /// <paramref name="config"/>. Float16 weights of the linear layers stay float16 on the device. Without waiting:
        /// works in the Editor and for bundled or already downloaded models on Windows, macOS, Linux, and iOS.
        /// </summary>
        /// <param name="modelId">The repository of the file, declared in a model-hub-manifest.json.</param>
        /// <param name="file">The <c>.safetensors</c> file in the repository.</param>
        /// <param name="config">The diffusers repository of the configs. Only its json and txt files are read.</param>
        public static StableDiffusionXLPipeline FromSingleFile(string modelId, string file, string config = DefaultSingleFileConfig,
            BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadSingleFileAsync(modelId, file, config, true, backend, null, default));
        }

        /// <inheritdoc cref="FromSingleFile"/>
        /// <remarks>Works on every platform except the Web.</remarks>
        public static Task<StableDiffusionXLPipeline> FromSingleFileAsync(string modelId, string file, string config = DefaultSingleFileConfig,
            BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadSingleFileAsync(modelId, file, config, false, backend, progress, cancellationToken);
        }

        private static async Task<StableDiffusionXLPipeline> LoadSingleFileAsync(string modelId, string file, string config, bool sync,
            BackendType backend, IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            var repos = await OpenAllAsync(sync, progress, cancellationToken, HubRequest.Files(modelId, file), ConfigFiles(config));
            var (weights, configs) = (repos[0], repos[1]);
            string path = await weights.GetFilePathAsync(file);
            var pipelineConfig = await LoadPipelineConfigAsync(configs);
            var unetConfig = await configs.ReadJsonAsync<UnetConfig>("unet/config.json");
            var vaeConfig = await configs.ReadJsonAsync<VaeConfig>("vae/config.json");
            var textEncoderConfig = await configs.ReadJsonAsync<TextEncoderConfig>("text_encoder/config.json");
            var textEncoder2Config = await configs.ReadJsonAsync<TextEncoderConfig>("text_encoder_2/config.json");
            var tokenizer = await LoadTokenizerAsync(configs);
            var tokenizer2 = await LoadTokenizerAsync(configs, "tokenizer_2");
            return await DisposeOnFailure(async track => {
                var scheduler = await Scheduler.FromPretrainedAsync(configs, backend); track(scheduler);
                var vaeDecoder = new VaeDecoder(StabilityCheckpoint.VaeDecoder(path, vaeConfig), vaeConfig, backend); track(vaeDecoder);
                var textEncoder = new TextEncoder(StabilityCheckpoint.TextEncoder(path, textEncoderConfig, openClip: false), textEncoderConfig, backend); track(textEncoder);
                var textEncoder2 = new TextEncoder(StabilityCheckpoint.TextEncoder(path, textEncoder2Config, openClip: true), textEncoder2Config, backend); track(textEncoder2);
                var unet = new Unet(StabilityCheckpoint.Unet(path, unetConfig), unetConfig, backend); track(unet);
                return new StableDiffusionXLPipeline(vaeDecoder, textEncoder, tokenizer, scheduler, unet, textEncoder2, tokenizer2, backend) {
                    ModelId = modelId,
                    Config = pipelineConfig,
                };
            });
        }

        /// <summary>The json and txt files of the parts of a diffusers repository: configs and tokenizers.</summary>
        private static HubRequest ConfigFiles(string repo) {
            return HubRequest.Select(repo, preview => Task.FromResult<IReadOnlyList<string>>(preview.Files.Where(IsConfigFile).ToList()));
        }

        private static bool IsConfigFile(string path) {
            string[] parts = path.Split('/');
            return parts.Length <= 2 && parts[0] != "vae_encoder"
                && (path.EndsWith(".json", StringComparison.Ordinal) || path.EndsWith(".txt", StringComparison.Ordinal));
        }
    }
}
