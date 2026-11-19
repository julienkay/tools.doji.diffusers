using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    public class VaeEncoder : IModel<VaeConfig>, IDisposable {

        public VaeConfig Config { get; }

        /// <summary>
        /// Which <see cref="BackendType"/> to run the model with.
        /// </summary>
        private BackendType Backend { get; set; } = BackendType.GPUCompute;

        /// <summary>
        /// The runtime model.
        /// </summary>
        private Model _model;

        private Worker _worker;

        public VaeEncoder(Model model, VaeConfig config, BackendType backend = BackendType.GPUCompute) {
            Config = config ?? new VaeConfig();
            Backend = backend;
            InitializeNetwork(model);
        }

        private void InitializeNetwork(Model vaeEncoder) {
            if (vaeEncoder == null) {
                throw new ArgumentException("VaeEncoder Model was null", nameof(vaeEncoder));
            }

            _model = UseLatentMean(vaeEncoder);
            _worker = new Worker(_model, Backend);
        }

        /// <summary>
        /// Encodes the image.
        /// </summary>
        public Tensor<float> Execute(Tensor<float> sample) {
            if (sample is null) {
                throw new ArgumentNullException(nameof(sample));
            }
            if (_model == null) {
                throw new NullReferenceException($"{nameof(_model)} was null");
            }
            if (_worker == null) {
                throw new NullReferenceException($"{nameof(_worker)} was null");
            }

            Ops.ThrowIfDisposed(sample);
            _worker.Schedule(sample);
            return _worker.PeekOutput(0) as Tensor<float>;
        }

        /// <summary>
        /// Returns a model whose only output is the latent.
        /// Older exports output a sampled latent (latent_sample). Optimum exports output the
        /// moments of the latent distribution (latent_parameters: mean and log variance, concatenated
        /// along the channels). For those, the latent is the mean, like diffusers'
        /// retrieve_latents with sample_mode "argmax".
        /// </summary>
        private Model UseLatentMean(Model model) {
            bool hasParameters = model.outputs.Exists(o => o.name == "latent_parameters");
            bool hasSample = model.outputs.Exists(o => o.name == "latent_sample");
            if (!hasParameters || hasSample) {
                return model;
            }
            int index = model.outputs.FindIndex(o => o.name == "latent_parameters");
            var graph = new FunctionalGraph();
            FunctionalTensor[] inputs = graph.AddInputs(model);
            FunctionalTensor parameters = Functional.Forward(model, inputs)[index];
            int latentChannels = Config.LatentChannels > 0 ? Config.LatentChannels : 4;
            FunctionalTensor mean = parameters.Narrow(1, 0, latentChannels);
            return graph.Compile(mean);
        }

        /// <summary>
        /// Loads the VAE encoder of a diffusion model through AI Model Hub.
        /// </summary>
        internal static Task<VaeEncoder> FromPretrainedAsync(PretrainedFiles files, BackendType backend) {
            return IModel<VaeConfig>.FromPretrainedAsync<VaeEncoder>(files, DiffusionModel.VaeEncoder, DiffusionModel.VaeEncoderConfig, backend);
        }

        public void Dispose() {
            _worker?.Dispose();
        }
    }
}