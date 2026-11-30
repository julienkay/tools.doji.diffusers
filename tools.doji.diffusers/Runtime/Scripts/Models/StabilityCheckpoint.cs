using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Builds the models of an original Stability AI checkpoint in one <c>.safetensors</c> file, for example
    /// <c>sd_xl_base_1.0.safetensors</c> or a fine-tune of it, as diffusers' <c>from_single_file</c> converts them. The
    /// configs come from a diffusers repository; the file holds only weights.
    /// </summary>
    internal static class StabilityCheckpoint {

        public static ModelFile Unet(string path, UnetConfig config, bool controlnetResiduals = false) {
            var graph = new FunctionalGraph();
            int layers = config.LayersPerBlock ?? 2;
            var w = new RenamedWeights(new SafetensorsWeights(path, graph),
                name => StabilityNames.Unet(name, layers, b => UnetGraph.HasAttention(config.UpBlockTypes[b])));
            return UnetGraph.Build(w, graph, config, controlnetResiduals);
        }

        /// <summary>The VAE decoder: the latents (batch, latent_channels, h, w) in, the image out.</summary>
        public static ModelFile VaeDecoder(string path, VaeConfig config) {
            var graph = new FunctionalGraph();
            int upBlocks = config.BlockOutChannels.Length;
            var w = new RenamedWeights(new SafetensorsWeights(path, graph), name => StabilityNames.VaePrefix + StabilityNames.Vae(name, upBlocks));
            var latents = graph.AddInput<float>(new DynamicTensorShape(-1, config.LatentChannels, -1, -1), "latent_sample");
            graph.AddOutput(VaeDecoderGraph.Decode(w, latents, config.NormNumGroups > 0 ? config.NormNumGroups : 32), "sample");
            return w.Compile();
        }

        /// <summary>
        /// The CLIP-L text encoder (<c>conditioner.embedders.0</c>) or, with <paramref name="openClip"/>, the OpenCLIP
        /// text encoder with its projection (<c>conditioner.embedders.1</c>) of SDXL.
        /// </summary>
        public static ModelFile TextEncoder(string path, TextEncoderConfig config, bool openClip) {
            var graph = new FunctionalGraph();
            var file = new SafetensorsWeights(path, graph);
            IWeights w = openClip
                ? new RenamedWeights(file, StabilityNames.OpenClip, StabilityNames.OpenClipTransposed)
                : new RenamedWeights(file, StabilityNames.Clip);
            return ClipTextGraph.Build(w, graph, config, withProjection: openClip);
        }
    }
}
