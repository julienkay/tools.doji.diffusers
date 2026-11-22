using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    public class Unet : ModelRunner, IModel<UnetConfig> {

        public UnetConfig Config { get; }

        /// <summary>
        /// The <c>timestep</c> input of the model.
        /// </summary>
        private readonly Model.Input _timestepInput;

        public Unet(Model model, UnetConfig config, BackendType backend = BackendType.GPUCompute)
            : base(model, backend, layersPerFrame: 300) {
            Config = config ?? new UnetConfig();
            _timestepInput = FindTimestepInput();
        }

        /// <summary>
        /// A model whose weights stay in <paramref name="file"/> until its worker needs them. It disposes the file.
        /// </summary>
        public Unet(ModelFile file, UnetConfig config, BackendType backend = BackendType.GPUCompute)
            : base(file, backend, layersPerFrame: 300) {
            Config = config ?? new UnetConfig();
            _timestepInput = FindTimestepInput();
        }

        private Model.Input FindTimestepInput() {
            foreach (Model.Input input in Inputs) {
                if (input.name == "timestep") {
                    return input;
                }
            }
            throw new ArgumentException("The unet model has no input named 'timestep'.");
        }

        public Tensor<float> Execute(
            Tensor<float> sample,
            Tensor timestep,
            Tensor<float> encoderHiddenStates,
            Tensor textEmbeds = null,
            Tensor timeIds = null)
        {
            return SyncTask.Run(ExecuteAsync(sample, timestep, encoderHiddenStates, textEmbeds, timeIds, sync: true));
        }

        public async Task<Tensor<float>> ExecuteAsync(
            Tensor<float> sample,
            Tensor timestep,
            Tensor<float> encoderHiddenStates,
            Tensor textEmbeds = null,
            Tensor timeIds = null,
            bool sync = false)
        {
            if (timestep != null && timestep.dataType != _timestepInput.dataType) {
                throw new ArgumentException($"This unet models expects timesteps with data type '{_timestepInput.dataType}'. " +
                    $"The timesteps your scheduler provided were of type '{timestep.dataType}'. " +
                    $"Make sure to use a scheduler that is supported for this model.");
            }
            SetInput("sample", sample);
            SetInput("timestep", timestep);
            SetInput("encoder_hidden_states", encoderHiddenStates);
            if (textEmbeds != null) {
                SetInput("text_embeds", textEmbeds);
            }
            if (timeIds != null) {
                SetInput("time_ids", timeIds);
            }
            await RunAsync(sync);
            return Worker.PeekOutput("out_sample") as Tensor<float>;
        }

        /// <summary>
        /// Creates the timestep input for a batch of <paramref name="shape"/>, in the data type of the model.
        /// </summary>
        public Tensor CreateTimestep(TensorShape shape, float t) {
            // Optimum exports declare the timestep as a scalar; one timestep then serves the whole batch.
            if (!_timestepInput.shape.isRankDynamic && _timestepInput.shape.rank == 0) {
                shape = new TensorShape();
            }
            return _timestepInput.dataType switch {
                DataType.Float => new Tensor<float>(shape, ArrayUtils.Full(shape.length, t)),
                DataType.Int => new Tensor<int>(shape, ArrayUtils.Full(shape.length, (int)t)),
                _ => throw new ArgumentException($"This unet models expects timesteps with data type '{_timestepInput.dataType}', " +
                    $"which is not supported yet."),
            };
        }

        /// <summary>
        /// Loads the Unet of a diffusion model through AI Model Hub.
        /// </summary>
        internal static Task<Unet> FromPretrainedAsync(ModelRepository files, BackendType backend) {
            return IModel<UnetConfig>.FromPretrainedAsync<Unet>(files, "unet", backend);
        }
    }
}
