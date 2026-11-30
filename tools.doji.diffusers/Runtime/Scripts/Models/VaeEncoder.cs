using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    public class VaeEncoder : ModelRunner, IModel<VaeConfig> {

        public VaeConfig Config { get; }

        public VaeEncoder(Model model, VaeConfig config, BackendType backend = BackendType.GPUCompute)
            : base(UseLatentMean(model, config ?? new VaeConfig()), backend, layersPerFrame: 50) {
            Config = config ?? new VaeConfig();
        }

        /// <summary>
        /// A model whose weights stay in <paramref name="file"/> until its worker needs them. It disposes the file.
        /// Its only output is the latent mean.
        /// </summary>
        internal VaeEncoder(ModelFile file, VaeConfig config, BackendType backend = BackendType.GPUCompute)
            : base(file, backend, layersPerFrame: 50) {
            Config = config ?? new VaeConfig();
        }

        /// <summary>
        /// Encodes the image into the mean of its latent distribution.
        /// </summary>
        public Tensor<float> Execute(Tensor<float> sample) {
            return SyncTask.Run(ExecuteAsync(sample, sync: true));
        }

        public async Task<Tensor<float>> ExecuteAsync(Tensor<float> sample, bool sync = false) {
            SetInput(0, sample);
            await RunAsync(sync);
            return Worker.PeekOutput(0) as Tensor<float>;
        }

        /// <summary>
        /// Returns a model whose only output is the latent.
        /// Older exports output a sampled latent (latent_sample). Optimum exports output the
        /// moments of the latent distribution (latent_parameters: mean and log variance, concatenated
        /// along the channels). For those, the latent is the mean, like diffusers'
        /// retrieve_latents with sample_mode "argmax".
        /// </summary>
        private static Model UseLatentMean(Model model, VaeConfig config) {
            if (model == null) {
                return null;
            }
            bool hasParameters = model.outputs.Exists(o => o.name == "latent_parameters");
            bool hasSample = model.outputs.Exists(o => o.name == "latent_sample");
            if (!hasParameters || hasSample) {
                return model;
            }
            int index = model.outputs.FindIndex(o => o.name == "latent_parameters");
            var graph = new FunctionalGraph();
            FunctionalTensor[] inputs = graph.AddInputs(model);
            FunctionalTensor parameters = Functional.Forward(model, inputs)[index];
            int latentChannels = config.LatentChannels > 0 ? config.LatentChannels : 4;
            FunctionalTensor mean = parameters.Narrow(1, 0, latentChannels);
            return graph.Compile(mean);
        }

        /// <summary>
        /// Loads the VAE encoder of a diffusion model through AI Model Hub.
        /// </summary>
        internal static async Task<VaeEncoder> FromPretrainedAsync(ModelRepository files, BackendType backend) {
            if (files.HasModel("vae_encoder")) {
                // The encoder changes its model to output the latent mean, so it needs the weights in memory.
                return await IModel<VaeConfig>.FromPretrainedAsync<VaeEncoder>(files, "vae_encoder", backend, inMemory: true);
            }
            // diffusers' own format: the encoder and the decoder in one file of the part vae.
            var config = await files.ReadJsonAsync<VaeConfig>("vae/config.json");
            string path = await files.GetSafetensorsFileAsync("vae");
            return new VaeEncoder(DiffusersWeights.VaeEncoder(path, config), config, backend);
        }
    }
}
