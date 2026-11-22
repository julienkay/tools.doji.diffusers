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
        internal static Task<TextEncoder> FromPretrainedAsync(ModelRepository files, string part, BackendType backend) {
            return IModel<TextEncoderConfig>.FromPretrainedAsync<TextEncoder>(files, part, backend);
        }
    }
}
