using Newtonsoft.Json;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The MMDiT of FLUX.2, diffusers' <c>Flux2Transformer2DModel</c>. Predicts the velocity of the packed image tokens.
    /// </summary>
    public class Flux2Transformer : ModelRunner, IModel<Flux2TransformerConfig> {

        public Flux2TransformerConfig Config { get; }

        public Flux2Transformer(Model model, Flux2TransformerConfig config, BackendType backend = BackendType.GPUCompute)
            : base(model, backend, layersPerFrame: 300) {
            Config = config ?? new Flux2TransformerConfig();
        }

        /// <summary>
        /// A model whose weights stay in <paramref name="file"/> until its worker needs them. It disposes the file.
        /// </summary>
        public Flux2Transformer(ModelFile file, Flux2TransformerConfig config, BackendType backend = BackendType.GPUCompute)
            : base(file, backend, layersPerFrame: 300) {
            Config = config ?? new Flux2TransformerConfig();
        }

        /// <param name="hiddenStates">The packed image tokens, (batch, image tokens, in_channels).</param>
        /// <param name="encoderHiddenStates">The prompt embeddings, (batch, text tokens, joint_attention_dim).</param>
        /// <param name="timestep">The timestep divided by 1000, (batch).</param>
        /// <param name="imgIds">The (t, h, w, l) position of each image token, (batch, image tokens, 4).</param>
        /// <param name="txtIds">The (t, h, w, l) position of each text token, (batch, text tokens, 4).</param>
        /// <returns>The predicted velocity, shaped like <paramref name="hiddenStates"/>. The next run overwrites it.</returns>
        public async Task<Tensor<float>> ExecuteAsync(
            Tensor<float> hiddenStates,
            Tensor<float> encoderHiddenStates,
            Tensor<float> timestep,
            Tensor<int> imgIds,
            Tensor<int> txtIds,
            bool sync = false)
        {
            SetInput("hidden_states", hiddenStates);
            SetInput("encoder_hidden_states", encoderHiddenStates);
            SetInput("timestep", timestep);
            SetInput("img_ids", imgIds);
            SetInput("txt_ids", txtIds);
            await RunAsync(sync);
            return Worker.PeekOutput("out_sample") as Tensor<float>;
        }

        /// <summary>
        /// Loads the transformer of a diffusion model through AI Model Hub.
        /// </summary>
        internal static Task<Flux2Transformer> FromPretrainedAsync(ModelRepository files, BackendType backend) {
            return IModel<Flux2TransformerConfig>.FromPretrainedAsync<Flux2Transformer>(files, "transformer", backend);
        }
    }

    public class Flux2TransformerConfig : Config {

        [JsonProperty("in_channels")]
        public int InChannels { get; set; } = 128;

        [JsonProperty("joint_attention_dim")]
        public int JointAttentionDim { get; set; } = 15360;
    }
}
