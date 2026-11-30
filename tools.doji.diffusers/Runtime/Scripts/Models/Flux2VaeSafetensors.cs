using System;
using System.Linq;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The decoder of diffusers' <c>AutoencoderKLFlux2</c>, the VAE of FLUX.2 and FLUX.3, from a <c>.safetensors</c>
    /// file or other <see cref="IWeights"/>, with the inputs and outputs of the ONNX export of <c>tools/flux2/flux2_onnx.py</c>: the packed latents
    /// (1, 4 * latent_channels, h, w) in, the image (1, 3, 16 h, 16 w) out. The graph undoes the batch norm of the
    /// latents and their 2x2 patches, as the pipelines of diffusers do before <c>vae.decode</c>.
    /// </summary>
    /// <remarks>
    /// The file has the tensor names of diffusers (<c>vae/diffusion_pytorch_model.safetensors</c>, for example
    /// <c>decoder.up_blocks.0.resnets.0</c>) or of Black Forest Labs (<c>ae.safetensors</c>, for example
    /// <c>decoder.up.3.block.0</c>, whose up blocks count from the last). The config comes from the shapes of the
    /// tensors; the encoder is never read.
    /// </remarks>
    internal static class Flux2VaeSafetensors {

        // diffusers' AutoencoderKLFlux2 defaults, which the file does not store.
        private const float BatchNormEps = 1e-4f;
        private const int Groups = 32;

        public static (ModelFile, VaeConfig) Build(string path) {
            var graph = new FunctionalGraph();
            return Build(new SafetensorsWeights(path, graph), graph, path);
        }

        /// <summary>
        /// Builds the decoder from the weights of any format, with the tensor names of diffusers or of Black Forest Labs.
        /// </summary>
        /// <param name="source">The name of the weights, for messages.</param>
        public static (ModelFile, VaeConfig) Build(IWeights w, FunctionalGraph graph, string source) {
            bool bfl = w.Has("decoder.mid.block_1.conv1.weight");
            if (!bfl && !w.Has("decoder.mid_block.resnets.0.conv1.weight")) {
                throw new ArgumentException($"{source} holds no VAE decoder of FLUX.2 or FLUX.3.");
            }
            if (bfl) {
                int count = VaeDecoderGraph.Count(w, "decoder.up.{0}.block.0.conv1.weight");
                // Black Forest Labs keep post_quant_conv in the decoder.
                w = new RenamedWeights(w, name => name.StartsWith("post_quant_conv.") ? "decoder." + name : StabilityNames.Vae(name, count));
            }
            int upBlocks = VaeDecoderGraph.Count(w, "decoder.up_blocks.{0}.resnets.0.conv1.weight");
            int layers = VaeDecoderGraph.Count(w, "decoder.up_blocks.0.resnets.{0}.conv1.weight");

            int packed = w.Shape("bn.running_mean")[0];
            int latentChannels = w.Shape("decoder.conv_in.weight")[1];
            var blockOut = Enumerable.Range(0, upBlocks).Select(i => w.Shape($"decoder.up_blocks.{i}.resnets.0.conv2.weight")[0]).Reverse().ToArray();
            var config = new VaeConfig {
                LatentChannels = latentChannels,
                BlockOutChannels = blockOut,
                LayersPerBlock = layers - 1,
                NormNumGroups = Groups,
                OutChannels = w.Shape("decoder.conv_out.weight")[0],
                PatchSize = new[] { 2, 2 },
            };

            var latents = graph.AddInput<float>(new DynamicTensorShape(1, packed, -1, -1), "latent_sample");
            var std = F.Sqrt(GraphLayers.Channel(w.Weight("bn.running_var")) + BatchNormEps);
            var x = latents * std + GraphLayers.Channel(w.Weight("bn.running_mean"));
            // _unpatchify_latents: channel 4 c + 2 dy + dx goes to pixel (2 y + dy, 2 x + dx) of channel c.
            x = x.PixelShuffle(2);
            graph.AddOutput(VaeDecoderGraph.Decode(w, x, Groups), "sample");
            return (w.Compile(), config);
        }
    }
}
