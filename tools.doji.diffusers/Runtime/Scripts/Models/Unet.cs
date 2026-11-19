using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    public class Unet : IModel<UnetConfig>, IDisposable {

        public UnetConfig Config { get; }

        /// <summary>
        /// Which <see cref="BackendType"/> to run the model with.
        /// </summary>
        private BackendType Backend { get; set; } = BackendType.GPUCompute;

        /// <summary>
        /// The runtime model.
        /// </summary>
        private Model _model;

        private Worker _worker;
        private Dictionary<string, Tensor> _inputs = new Dictionary<string, Tensor>();

        public Unet(Model model, UnetConfig config, BackendType backend = BackendType.GPUCompute) {
            Config = config ?? new UnetConfig();
            Backend = backend;
            InitializeNetwork(model);
        }

        private void InitializeNetwork(Model unet) {
            if (unet == null) {
                throw new ArgumentException("Unet Model was null", nameof(unet));
            }

            _model = unet;
            _worker = new Worker(_model, Backend);
        }

        public Tensor<float> Execute(
            Tensor<float> sample,
            Tensor timestep,
            Tensor<float> encoderHiddenStates,
            Tensor textEmbeds = null,
            Tensor timeIds = null)
        {
            SetInputs(sample, timestep, encoderHiddenStates, textEmbeds, timeIds);
            _worker.Schedule(_inputs);
            return _worker.PeekOutput("out_sample") as Tensor<float>;
        }

        public async Task<Tensor<float>> ExecuteAsync(
            Tensor<float> sample,
            Tensor timestep,
            Tensor<float> encoderHiddenStates,
            Tensor textEmbeds = null,
            Tensor timeIds = null)
        {
            SetInputs(sample, timestep, encoderHiddenStates, textEmbeds, timeIds);
            var schedule = _worker.ScheduleIterable(_inputs);
            int i = 0;
            while (schedule.MoveNext()) {
                if (++i % 300 == 0) {
                    await Task.Yield();
                }
            }
            return _worker.PeekOutput("out_sample") as Tensor<float>;
        }

        /// <summary>
        /// Checks the inputs of one Unet run and sets them on the worker inputs.
        /// </summary>
        private void SetInputs(
            Tensor<float> sample,
            Tensor timestep,
            Tensor<float> encoderHiddenStates,
            Tensor textEmbeds,
            Tensor timeIds)
        {
            if (sample is null) {
                throw new ArgumentNullException(nameof(sample));
            }
            if (timestep is null) {
                throw new ArgumentNullException(nameof(timestep));
            }
            if (encoderHiddenStates is null) {
                throw new ArgumentNullException(nameof(encoderHiddenStates));
            }
            if (_model == null) {
                throw new NullReferenceException($"{nameof(_model)} was null");
            }
            if (_worker == null) {
                throw new NullReferenceException($"{nameof(_worker)} was null");
            }
            if (timestep.dataType != TimestepInput.dataType) {
                throw new ArgumentException($"This unet models expects timesteps with data type '{TimestepInput.dataType}'. " +
                    $"The timesteps your scheduler provided were of type '{timestep.dataType}'. " +
                    $"Make sure to use a scheduler that is supported for this model.");
            }
            // A disposed input has no data; the worker would read freed memory without an error.
            Ops.ThrowIfDisposed(sample);
            Ops.ThrowIfDisposed(timestep);
            Ops.ThrowIfDisposed(encoderHiddenStates);
            Ops.ThrowIfDisposed(textEmbeds);
            Ops.ThrowIfDisposed(timeIds);

            _inputs.Clear();
            _inputs["sample"] = sample;
            _inputs["timestep"] = timestep;
            _inputs["encoder_hidden_states"] = encoderHiddenStates;
            if (textEmbeds != null) {
                _inputs["text_embeds"] = textEmbeds;
            }
            if (timeIds != null) {
                _inputs["time_ids"] = timeIds;
            }
        }

        /// <summary>
        /// The <c>timestep</c> input of the model.
        /// </summary>
        private Model.Input TimestepInput {
            get {
                foreach (var input in _model.inputs) {
                    if (input.name == "timestep") {
                        return input;
                    }
                }
                throw new InvalidOperationException("The unet model has no input named 'timestep'.");
            }
        }

        public Tensor CreateTimestep(TensorShape shape, float t) {
            if (_model == null) {
                throw new NullReferenceException($"{nameof(_model)} was null");
            }
            var timestepInput = TimestepInput;
            // Optimum exports declare the timestep as a scalar; one timestep then serves the whole batch.
            if (timestepInput.shape.isRankDynamic == false && timestepInput.shape.rank == 0) {
                shape = new TensorShape();
            }
            switch (timestepInput.dataType) {
                case DataType.Float:
                    return new Tensor<float>(shape, ArrayUtils.Full(shape.length, (float)t));
                case DataType.Int:
                    return new Tensor<int>(shape, ArrayUtils.Full(shape.length, (int)t));
                default:
                    throw new ArgumentException($"This unet models expects timesteps with data type '{timestepInput.dataType}', " +
                        $"which is not supported yet.");
            }
        }

        /// <summary>
        /// Loads the Unet of a diffusion model through AI Model Hub.
        /// </summary>
        internal static Task<Unet> FromPretrainedAsync(PretrainedFiles files, BackendType backend) {
            return IModel<UnetConfig>.FromPretrainedAsync<Unet>(files, DiffusionModel.Unet, DiffusionModel.UnetConfig, backend);
        }

        public void Dispose() {
            _worker?.Dispose();
        }
    }
}