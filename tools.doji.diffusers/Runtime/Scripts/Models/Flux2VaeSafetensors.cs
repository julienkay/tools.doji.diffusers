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

        private const float Eps = 1e-6f;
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
            int upBlocks = Count(w, bfl ? "decoder.up.{0}.block.0.conv1.weight" : "decoder.up_blocks.{0}.resnets.0.conv1.weight");
            int layers = Count(w, bfl ? "decoder.up.0.block.{0}.conv1.weight" : "decoder.up_blocks.0.resnets.{0}.conv1.weight");

            // The diffusers name of each tensor, in the names of the file.
            string Name(string name) {
                if (!bfl) {
                    return name;
                }
                if (name.StartsWith("post_quant_conv.")) {
                    return "decoder." + name;
                }
                name = name.Replace("decoder.mid_block.resnets.0.", "decoder.mid.block_1.")
                    .Replace("decoder.mid_block.resnets.1.", "decoder.mid.block_2.")
                    .Replace("decoder.mid_block.attentions.0.group_norm.", "decoder.mid.attn_1.norm.")
                    .Replace("decoder.mid_block.attentions.0.to_q.", "decoder.mid.attn_1.q.")
                    .Replace("decoder.mid_block.attentions.0.to_k.", "decoder.mid.attn_1.k.")
                    .Replace("decoder.mid_block.attentions.0.to_v.", "decoder.mid.attn_1.v.")
                    .Replace("decoder.mid_block.attentions.0.to_out.0.", "decoder.mid.attn_1.proj_out.")
                    .Replace("decoder.conv_norm_out.", "decoder.norm_out.")
                    .Replace(".conv_shortcut.", ".nin_shortcut.");
                const string up = "decoder.up_blocks.";
                if (name.StartsWith(up)) {
                    int dot = name.IndexOf('.', up.Length);
                    int i = int.Parse(name.Substring(up.Length, dot - up.Length));
                    string rest = name.Substring(dot + 1).Replace("resnets.", "block.").Replace("upsamplers.0.", "upsample.");
                    name = $"decoder.up.{upBlocks - 1 - i}.{rest}";
                }
                return name;
            }
            FunctionalTensor W(string name, params int[] shape) => w.Weight(Name(name), shape);
            int[] Shape(string name) => w.Shape(Name(name));

            int packed = Shape("bn.running_mean")[0];
            int latentChannels = Shape("decoder.conv_in.weight")[1];
            var blockOut = Enumerable.Range(0, upBlocks).Select(i => Shape($"decoder.up_blocks.{i}.resnets.0.conv2.weight")[0]).Reverse().ToArray();
            var config = new VaeConfig {
                LatentChannels = latentChannels,
                BlockOutChannels = blockOut,
                LayersPerBlock = layers - 1,
                NormNumGroups = Groups,
                OutChannels = Shape("decoder.conv_out.weight")[0],
                PatchSize = new[] { 2, 2 },
            };

            var latents = graph.AddInput<float>(new DynamicTensorShape(1, packed, -1, -1), "latent_sample");
            FunctionalTensor Channel(FunctionalTensor x) => x.Reshape(new[] { 1, -1, 1, 1 });
            var std = F.Sqrt(Channel(W("bn.running_var")) + BatchNormEps);
            var x = latents * std + Channel(W("bn.running_mean"));
            // _unpatchify_latents: channel 4 c + 2 dy + dx goes to pixel (2 y + dy, 2 x + dx) of channel c.
            x = x.PixelShuffle(2);

            FunctionalTensor Conv(FunctionalTensor input, string name) {
                int[] s = Shape(name + ".weight");
                return F.Conv2D(input, W(name + ".weight"), W(name + ".bias"), 1, s[2] / 2);
            }
            // GroupNorm: the mean and variance of each group of channels, applied to its channels.
            FunctionalTensor GroupNorm(FunctionalTensor input, string name) {
                int c = Shape(name + ".weight")[0];
                var grouped = input.Reshape(new[] { 1, Groups, c / Groups, -1 });
                var mean = F.ReduceMean(grouped, new[] { 2, 3 }, true);
                var variance = F.ReduceMean(F.Square(grouped - mean), new[] { 2, 3 }, true);
                var perChannel = F.Constant(new Tensor<float>(new TensorShape(1, 1, c / Groups, 1), Enumerable.Repeat(1f, c / Groups).ToArray()));
                FunctionalTensor Expand(FunctionalTensor stat) => (stat * perChannel).Reshape(new[] { 1, c, 1, 1 });
                return (input - Expand(mean)) / F.Sqrt(Expand(variance) + Eps) * Channel(W(name + ".weight")) + Channel(W(name + ".bias"));
            }
            FunctionalTensor Resnet(FunctionalTensor input, string name) {
                var h = Conv(Silu(GroupNorm(input, name + ".norm1")), name + ".conv1");
                h = Conv(Silu(GroupNorm(h, name + ".norm2")), name + ".conv2");
                var shortcut = w.Has(Name(name + ".conv_shortcut.weight")) ? Conv(input, name + ".conv_shortcut") : input;
                return shortcut + h;
            }
            // The attention of the mid block: one head over all positions, with a residual connection.
            FunctionalTensor Attention(FunctionalTensor input, string name) {
                int c = Shape(name + ".to_q.weight")[0];
                var tokens = GroupNorm(input, name + ".group_norm").Reshape(new[] { 1, c, -1 }).Transpose(1, 2);
                FunctionalTensor Linear(FunctionalTensor t, string layer) => F.MatMul(t, W(layer + ".weight", c, c).Transpose(0, 1)) + W(layer + ".bias");
                var q = Linear(tokens, name + ".to_q").Unsqueeze(1);
                var k = Linear(tokens, name + ".to_k").Unsqueeze(1);
                var v = Linear(tokens, name + ".to_v").Unsqueeze(1);
                var attention = Doji.AI.Attention.ScaledDotProductAttention(q, k, v, null, 1f / MathF.Sqrt(c)).Reshape(new[] { 1, -1, c });
                var output = Linear(attention, name + ".to_out.0").Transpose(1, 2).ReshapeLike(input);
                return input + output;
            }

            x = Conv(x, "post_quant_conv");
            x = Conv(x, "decoder.conv_in");
            x = Resnet(x, "decoder.mid_block.resnets.0");
            x = Attention(x, "decoder.mid_block.attentions.0");
            x = Resnet(x, "decoder.mid_block.resnets.1");
            for (int i = 0; i < upBlocks; i++) {
                for (int j = 0; j < layers; j++) {
                    x = Resnet(x, $"decoder.up_blocks.{i}.resnets.{j}");
                }
                if (i < upBlocks - 1) {
                    x = Conv(F.Interpolate(x, scaleFactor: new[] { 2f, 2f }), $"decoder.up_blocks.{i}.upsamplers.0.conv");
                }
            }
            x = Conv(Silu(GroupNorm(x, "decoder.conv_norm_out")), "decoder.conv_out");
            graph.AddOutput(x, "sample");
            return (w.Compile(), config);
        }

        private static int Count(IWeights w, string format) {
            int count = 0;
            while (w.Has(string.Format(format, count))) {
                count++;
            }
            return count;
        }

        private static FunctionalTensor Silu(FunctionalTensor x) => x * F.Sigmoid(x);
    }
}
