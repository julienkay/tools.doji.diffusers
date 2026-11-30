using Doji.AI.ModelHub;
using Doji.Downloads;
using Doji.Gguf;
using System;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    public class TextEncoder : ModelRunner, IModel<TextEncoderConfig> {

        public TextEncoderConfig Config { get; }

        private readonly ModelOutput _output = new ModelOutput();

        public TextEncoder(Model model, TextEncoderConfig config, BackendType backend = BackendType.GPUCompute)
            : base(model, backend, layersPerFrame: 100) {
            Config = config ?? new TextEncoderConfig();
        }

        /// <summary>
        /// A model whose weights stay in <paramref name="file"/> until its worker needs them. It disposes the file.
        /// </summary>
        public TextEncoder(ModelFile file, TextEncoderConfig config, BackendType backend = BackendType.GPUCompute)
            : base(file, backend, layersPerFrame: 100) {
            Config = config ?? new TextEncoderConfig();
        }

        /// <summary>
        /// Encodes the token ids. The outputs belong to the encoder: the next run overwrites them.
        /// Use <see cref="CopyOutput(int)"/> to keep one.
        /// </summary>
        public ModelOutput Execute(Tensor<int> inputIds) {
            return SyncTask.Run(ExecuteAsync(inputIds, sync: true));
        }

        public async Task<ModelOutput> ExecuteAsync(Tensor<int> inputIds, bool sync = false) {
            SetInput(0, inputIds);
            await RunAsync(sync);
            _output.GetOutputs(Outputs, Worker);
            return _output;
        }

        /// <summary>
        /// Encodes the token ids with their attention mask, for encoders that take one (Qwen3).
        /// </summary>
        public async Task<ModelOutput> ExecuteAsync(Tensor<int> inputIds, Tensor<int> attentionMask, bool sync = false) {
            SetInput("input_ids", inputIds);
            SetInput("attention_mask", attentionMask);
            await RunAsync(sync);
            _output.GetOutputs(Outputs, Worker);
            return _output;
        }

        /// <summary>
        /// Encodes the token ids with their attention mask and the positions of their rotary embedding, for encoders
        /// that take them (Qwen3-VL of FLUX.3).
        /// </summary>
        public async Task<ModelOutput> ExecuteAsync(Tensor<int> inputIds, Tensor<int> attentionMask, Tensor<int> positionIds, bool sync = false) {
            SetInput("input_ids", inputIds);
            SetInput("attention_mask", attentionMask);
            SetInput("position_ids", positionIds);
            await RunAsync(sync);
            _output.GetOutputs(Outputs, Worker);
            return _output;
        }

        /// <summary>
        /// Copies an output of the last run. A negative index counts from the last output.
        /// </summary>
        public Tensor CopyOutput(int index) {
            // wrap around to allow for negative indexing
            index = (_output.Count + (index % _output.Count)) % _output.Count;
            Tensor output = null;
            Worker.CopyOutput(index, ref output);
            return output;
        }

        /// <summary>
        /// Loads a text encoder of a diffusion model through AI Model Hub.
        /// </summary>
        internal static async Task<TextEncoder> FromPretrainedAsync(ModelRepository files, string part, BackendType backend) {
            if (files.HasModel(part)) {
                return await IModel<TextEncoderConfig>.FromPretrainedAsync<TextEncoder>(files, part, backend);
            }
            // transformers' own format: model.safetensors
            var config = await files.ReadJsonAsync<TextEncoderConfig>($"{part}/config.json");
            string path = await files.GetSafetensorsFileAsync(part);
            return new TextEncoder(DiffusersWeights.TextEncoder(path, config), config, backend);
        }

        /// <summary>
        /// Loads a text encoder from a GGUF file of llama.cpp: the Qwen3 model of FLUX.2 [klein], for example
        /// <c>Qwen3-4B-Q8_0.gguf</c> of <c>unsloth/Qwen3-4B-GGUF</c> for FLUX.2 [klein] 4B, or the Qwen3-VL language
        /// model of FLUX.3 [klein], for example <c>text_encoders/Qwen3-VL-4B-Instruct-Q8_0.gguf</c> of
        /// <c>AtomicChat/FLUX-3-Image-Klein-GGUF</c>. Quantized linear weights stay quantized on the device. Pass it to
        /// <see cref="Flux2KleinPipeline.FromPretrained"/> or to the constructor of <see cref="Flux3KleinPipeline"/>: the
        /// pipeline builds it for its <c>text_encoder_out_layers</c>, and the layers after the last of them are never
        /// read. Without waiting: works in the Editor and for bundled or already downloaded models on
        /// Windows, macOS, Linux, and iOS.
        /// </summary>
        /// <param name="modelId">The repository of the file, declared in a model-hub-manifest.json.</param>
        /// <param name="ggufFile">The GGUF file in the repository.</param>
        public static TextEncoder FromSingleFile(string modelId, string ggufFile, BackendType backend = BackendType.GPUCompute) {
            return SyncTask.Run(LoadSingleFileAsync(modelId, ggufFile, true, backend, null, default));
        }

        /// <inheritdoc cref="FromSingleFile"/>
        /// <remarks>Works on every platform except the Web.</remarks>
        public static Task<TextEncoder> FromSingleFileAsync(string modelId, string ggufFile, BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return LoadSingleFileAsync(modelId, ggufFile, false, backend, progress, cancellationToken);
        }

        private static async Task<TextEncoder> LoadSingleFileAsync(string modelId, string ggufFile, bool sync, BackendType backend,
            IProgress<DownloadProgress> progress, CancellationToken cancellationToken) {
            var files = await DiffusionPipeline.OpenAsync(modelId, HubRequest.Files(modelId, ggufFile), sync, progress, cancellationToken);
            return FromGguf(await files.GetFilePathAsync(ggufFile), backend);
        }

        /// <summary>
        /// The text encoder of the GGUF file at <paramref name="path"/>, built by <see cref="SetOutLayers"/>: FLUX.3's
        /// for a Qwen3-VL file (<c>qwen3vl</c>), FLUX.2's otherwise.
        /// </summary>
        internal static TextEncoder FromGguf(string path, BackendType backend) {
            var file = GgufFile.Open(path);
            Transformers.LlamaGguf.Config(file); // fails now for a file of another architecture
            if (file.Architecture == "qwen3vl") {
                return new TextEncoder(layers => Flux3Gguf.BuildTextEncoder(file, layers), backend);
            }
            return new TextEncoder(layers => Flux2Gguf.BuildTextEncoder(file, layers), backend);
        }

        private Func<int[], ModelFile> _build;

        private TextEncoder(Func<int[], ModelFile> build, BackendType backend) : base(backend, layersPerFrame: 100) {
            Config = new TextEncoderConfig();
            _build = build;
        }

        /// <summary>
        /// Builds a text encoder from <see cref="FromSingleFile"/> for the hidden states of <paramref name="layers"/>,
        /// the <c>text_encoder_out_layers</c> of the pipeline. Does nothing for a text encoder that has its model.
        /// </summary>
        internal void SetOutLayers(int[] layers) {
            if (_build == null) {
                return;
            }
            SetModelFile(_build(layers ?? throw new InvalidOperationException("The pipeline config has no text_encoder_out_layers.")));
            _build = null;
        }
    }
}
