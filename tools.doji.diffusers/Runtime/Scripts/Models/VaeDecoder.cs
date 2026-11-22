using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    public class VaeDecoder : ModelRunner, IModel<VaeConfig> {

        public VaeConfig Config { get; }

        public VaeDecoder(Model model, VaeConfig config, BackendType backend = BackendType.GPUCompute)
            : base(model, backend, layersPerFrame: 50) {
            Config = config ?? new VaeConfig();
        }

        /// <summary>
        /// A model whose weights stay in <paramref name="file"/> until its worker needs them. It disposes the file.
        /// </summary>
        public VaeDecoder(ModelFile file, VaeConfig config, BackendType backend = BackendType.GPUCompute)
            : base(file, backend, layersPerFrame: 50) {
            Config = config ?? new VaeConfig();
        }

        public Tensor<float> Execute(Tensor<float> latentSample) {
            return SyncTask.Run(ExecuteAsync(latentSample, sync: true));
        }

        public async Task<Tensor<float>> ExecuteAsync(Tensor<float> latentSample, bool sync = false) {
            SetInput(0, latentSample);
            await RunAsync(sync);
            return Worker.PeekOutput("sample") as Tensor<float>;
        }

        /// <summary>
        /// Loads the VAE decoder of a diffusion model through AI Model Hub.
        /// </summary>
        internal static Task<VaeDecoder> FromPretrainedAsync(ModelRepository files, BackendType backend) {
            return IModel<VaeConfig>.FromPretrainedAsync<VaeDecoder>(files, "vae_decoder", backend);
        }
    }
}
