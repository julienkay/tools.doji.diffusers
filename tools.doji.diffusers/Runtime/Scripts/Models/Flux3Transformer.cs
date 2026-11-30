using Doji.AI.ModelHub;
using Doji.Downloads;
using Doji.Gguf;
using Newtonsoft.Json;
using System;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The transformer of FLUX.3, diffusers' <c>Flux3Transformer2DModel</c>. Predicts the velocity of the packed image
    /// tokens. Only text-to-image runs: it takes no reference images.
    /// </summary>
    public class Flux3Transformer : ModelRunner {

        public Flux3TransformerConfig Config { get; }

        /// <summary>
        /// A model whose weights stay in <paramref name="file"/> until its worker needs them. It disposes the file.
        /// </summary>
        public Flux3Transformer(ModelFile file, Flux3TransformerConfig config, BackendType backend = BackendType.GPUCompute)
            : base(file, backend, layersPerFrame: 300) {
            Config = config ?? new Flux3TransformerConfig();
        }

        /// <param name="hiddenStates">The packed image tokens, (batch, image tokens, in_channels).</param>
        /// <param name="encoderHiddenStates">The prompt embeddings, (batch, text tokens, joint_attention_dim).</param>
        /// <param name="timestep">The timestep divided by 1000, (batch).</param>
        /// <param name="targetTimestep">The timestep that the step jumps to, divided by 1000, (batch). Only for a flow
        /// map (<see cref="Flux3TransformerConfig.FlowMap"/>), null otherwise.</param>
        /// <param name="imgIds">The (t, h, w, l) position of each image token, (batch, image tokens, 4).</param>
        /// <param name="txtIds">The (t, h, w, l) position of each text token, (batch, text tokens, 4).</param>
        /// <returns>The predicted velocity, shaped like <paramref name="hiddenStates"/>. The next run overwrites it.</returns>
        public async Task<Tensor<float>> ExecuteAsync(
            Tensor<float> hiddenStates,
            Tensor<float> encoderHiddenStates,
            Tensor<float> timestep,
            Tensor<float> targetTimestep,
            Tensor<float> imgIds,
            Tensor<float> txtIds,
            bool sync = false)
        {
            if ((targetTimestep != null) != Config.FlowMap) {
                throw new ArgumentException("A flow-map transformer needs the target timestep, and only a flow-map transformer takes it.", nameof(targetTimestep));
            }
            SetInput("hidden_states", hiddenStates);
            SetInput("encoder_hidden_states", encoderHiddenStates);
            SetInput("timestep", timestep);
            if (targetTimestep != null) {
                SetInput("target_timestep", targetTimestep);
            }
            SetInput("img_ids", imgIds);
            SetInput("txt_ids", txtIds);
            await RunAsync(sync);
            return Worker.PeekOutput("out_sample") as Tensor<float>;
        }

        /// <summary>
        /// Loads the transformer from a GGUF file with the tensor names of Black Forest Labs, for example
        /// <c>FLUX-3-Image-Klein-Q8_0.gguf</c> of <c>AtomicChat/FLUX-3-Image-Klein-GGUF</c>, as diffusers'
        /// <c>from_single_file</c> with a <c>GGUFQuantizationConfig</c>. Quantized linear weights stay quantized on the
        /// device. Pass it to the constructor of <see cref="Flux3KleinPipeline"/>. Without waiting: works in the Editor and
        /// for bundled or already downloaded models on Windows, macOS, Linux, and iOS.
        /// </summary>
        /// <param name="modelId">The repository of the file, declared in a model-hub-manifest.json.</param>
        /// <param name="ggufFile">The GGUF file in the repository.</param>
        public static Flux3Transformer FromSingleFile(string modelId, string ggufFile, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadSingleFileAsync(modelId, ggufFile, true, backend, null, default));
        }

        /// <inheritdoc cref="FromSingleFile"/>
        /// <remarks>Works on every platform except the Web.</remarks>
        public static Task<Flux3Transformer> FromSingleFileAsync(string modelId, string ggufFile, BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadSingleFileAsync(modelId, ggufFile, false, backend, progress, cancellationToken);
        }

        private static async Task<Flux3Transformer> LoadSingleFileAsync(string modelId, string ggufFile, bool sync, BackendType backend,
            IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            var files = await DiffusionPipeline.OpenAsync(modelId, HubRequest.Files(modelId, ggufFile), sync, progress, cancellationToken);
            return FromGguf(await files.GetFilePathAsync(ggufFile), backend);
        }

        /// <summary>Loads the transformer from the GGUF file at <paramref name="path"/>.</summary>
        internal static Flux3Transformer FromGguf(string path, BackendType backend) {
            var file = GgufFile.Open(path);
            return new Flux3Transformer(Flux3Gguf.BuildTransformer(file), Flux3Gguf.Config(file), backend);
        }
    }

    public class Flux3TransformerConfig : Config {

        [JsonProperty("in_channels")]
        public int InChannels { get; set; } = 128;

        [JsonProperty("joint_attention_dim")]
        public int JointAttentionDim { get; set; } = 20480;

        /// <summary>
        /// A step-distilled model, which takes the timestep that each step jumps to.
        /// </summary>
        [JsonProperty("flow_map")]
        public bool FlowMap { get; set; }
    }
}
