using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Builds the models of a repository in diffusers' own format from their <c>.safetensors</c> weights, for example
    /// <c>unet/diffusion_pytorch_model.safetensors</c>, as diffusers' <c>from_pretrained</c> loads them. A part loads
    /// from these weights when the repository has no ONNX or <c>.sentis</c> model of it.
    /// </summary>
    internal static class DiffusersWeights {

        public static ModelFile Unet(string path, UnetConfig config, bool controlnetResiduals) {
            var graph = new FunctionalGraph();
            return UnetGraph.Build(new SafetensorsWeights(path, graph), graph, config, controlnetResiduals);
        }

        public static ModelFile ControlNet(string path, ControlNetConfig config) {
            var graph = new FunctionalGraph();
            return ControlNetGraph.Build(new SafetensorsWeights(path, graph), graph, config);
        }

        /// <summary>The decoder of an <c>AutoencoderKL</c> (<c>vae</c>): the latents in, the image out.</summary>
        public static ModelFile VaeDecoder(string path, VaeConfig config) {
            var graph = new FunctionalGraph();
            var w = new SafetensorsWeights(path, graph);
            var latents = graph.AddInput<float>(new DynamicTensorShape(-1, config.LatentChannels > 0 ? config.LatentChannels : 4, -1, -1), "latent_sample");
            graph.AddOutput(VaeDecoderGraph.Decode(w, latents, Groups(config)), "sample");
            return w.Compile();
        }

        /// <summary>The encoder of an <c>AutoencoderKL</c> (<c>vae</c>): the image in, the latent mean out.</summary>
        public static ModelFile VaeEncoder(string path, VaeConfig config) {
            var graph = new FunctionalGraph();
            var w = new SafetensorsWeights(path, graph);
            var image = graph.AddInput<float>(new DynamicTensorShape(-1, config.InChannels > 0 ? config.InChannels : 3, -1, -1), "sample");
            int latentChannels = config.LatentChannels > 0 ? config.LatentChannels : 4;
            graph.AddOutput(VaeEncoderGraph.Encode(w, image, Groups(config), latentChannels), "latent_sample");
            return w.Compile();
        }

        /// <summary>
        /// A CLIP text encoder of transformers (<c>text_encoder</c>, <c>text_encoder_2</c>), with its projection when the
        /// weights have one. transformers 5 saves the weights without the <c>text_model.</c> prefix; both load.
        /// </summary>
        public static ModelFile TextEncoder(string path, TextEncoderConfig config) {
            var graph = new FunctionalGraph();
            var file = new SafetensorsWeights(path, graph);
            IWeights w = file.Has("text_model.embeddings.token_embedding.weight")
                ? file
                : new RenamedWeights(file, name => name.StartsWith("text_model.") ? name.Substring("text_model.".Length) : name);
            return ClipTextGraph.Build(w, graph, config, withProjection: w.Has("text_projection.weight"));
        }

        private static int Groups(VaeConfig config) => config.NormNumGroups > 0 ? config.NormNumGroups : 32;
    }
}
