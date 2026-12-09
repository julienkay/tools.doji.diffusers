using Newtonsoft.Json;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The drawing model of RD Flow 64, <c>PixelFlowModel</c> of rdflow: predicts the clean image and the palette
    /// pointer logits from a noisy image. <see cref="RDFlowGraph"/> describes its inputs and outputs.
    /// </summary>
    public class RDFlowModel : ModelRunner {

        public RDFlowConfig Config { get; }

        /// <summary>
        /// A model whose weights stay in <paramref name="file"/> until its worker needs them. It disposes the file.
        /// </summary>
        internal RDFlowModel(ModelFile file, RDFlowConfig config, BackendType backend) : base(file, backend, layersPerFrame: 300) {
            Config = config;
        }

        /// <summary>Builds the model from the <c>.safetensors</c> file at <paramref name="path"/> and its config.</summary>
        internal static RDFlowModel FromSafetensors(string path, RDFlowConfig config, BackendType backend) {
            var graph = new FunctionalGraph();
            return new RDFlowModel(RDFlowGraph.Build(new SafetensorsWeights(path, graph), graph, config.Architecture), config, backend);
        }

        /// <summary>
        /// Runs the model. The outputs belong to the model: the next run overwrites them.
        /// </summary>
        internal async Task<(Tensor<float> x0, Tensor<float> logits)> ExecuteAsync(
            Tensor<float> sample, Tensor<float> selfCond, Tensor<float> timestep, Tensor<float> text, Tensor<float> textMask,
            Tensor<int> bg, Tensor<float> paletteFeatures, Tensor<int> paletteRamp, Tensor<float> paletteLevel,
            Tensor<float> paletteValid, bool sync) {
            SetInput("sample", sample);
            SetInput("self_cond", selfCond);
            SetInput("timestep", timestep);
            SetInput("text", text);
            SetInput("text_mask", textMask);
            SetInput("bg", bg);
            SetInput("palette_features", paletteFeatures);
            SetInput("palette_ramp", paletteRamp);
            SetInput("palette_level", paletteLevel);
            SetInput("palette_valid", paletteValid);
            await RunAsync(sync);
            return (Worker.PeekOutput("x0") as Tensor<float>, Worker.PeekOutput("logits") as Tensor<float>);
        }
    }

    /// <summary>The <c>config.json</c> of an RD Flow 64 repository.</summary>
    public class RDFlowConfig {

        [JsonProperty("resolution")]
        public int Resolution { get; set; } = 64;

        [JsonProperty("text_encoder")]
        public RDFlowTextEncoderConfig TextEncoder { get; set; } = new();

        [JsonProperty("sampler")]
        public RDFlowSamplerConfig Sampler { get; set; } = new();

        [JsonProperty("config")]
        public RDFlowArchitecture Architecture { get; set; } = new();
    }

    public class RDFlowTextEncoderConfig {

        /// <summary>The decoder layers of Qwen3-VL whose output, after the final norm, makes the text features.</summary>
        [JsonProperty("layers")]
        public int Layers { get; set; } = 27;

        [JsonProperty("max_tokens")]
        public int MaxTokens { get; set; } = 512;
    }

    public class RDFlowSamplerConfig {

        [JsonProperty("steps")]
        public int Steps { get; set; } = 16;

        [JsonProperty("guidance")]
        public float Guidance { get; set; } = 4f;

        /// <summary>The range of t in which the steps use classifier-free guidance.</summary>
        [JsonProperty("guidance_interval")]
        public float[] GuidanceInterval { get; set; } = { 0f, 0.9f };

        [JsonProperty("shift")]
        public float Shift { get; set; } = 3f;
    }

    /// <summary>rdflow's <c>FlowConfig</c>.</summary>
    public class RDFlowArchitecture {
        [JsonProperty("size")] public int Size { get; set; } = 64;
        [JsonProperty("d0")] public int D0 { get; set; } = 128;
        [JsonProperty("d1")] public int D1 { get; set; } = 256;
        [JsonProperty("dc")] public int Dc { get; set; } = 1024;
        [JsonProperty("head_dim")] public int HeadDim { get; set; } = 64;
        [JsonProperty("depth0")] public int Depth0 { get; set; } = 2;
        [JsonProperty("depth1")] public int Depth1 { get; set; } = 2;
        [JsonProperty("depth_core")] public int DepthCore { get; set; } = 16;
        [JsonProperty("window")] public int Window { get; set; } = 8;
        [JsonProperty("text_dim")] public int TextDim { get; set; } = 2560;
        [JsonProperty("n_registers")] public int NRegisters { get; set; } = 4;
        [JsonProperty("dk")] public int Dk { get; set; } = 128;
        [JsonProperty("colour_freqs")] public int ColourFreqs { get; set; } = 8;
        [JsonProperty("rope_theta")] public float RopeTheta { get; set; } = 100f;
        [JsonProperty("core_level")] public int CoreLevel { get; set; } = 2;
        [JsonProperty("palette_tokens")] public bool PaletteTokens { get; set; } = true;
        [JsonProperty("self_cond")] public bool SelfCond { get; set; } = true;
        [JsonProperty("attrs")] public bool Attrs { get; set; } = true;
        [JsonProperty("text_adapter")] public int TextAdapter { get; set; } = 2;
        [JsonProperty("bg_mode")] public bool BgMode { get; set; } = true;
    }
}
