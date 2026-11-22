using System;
using System.Collections;
using System.Collections.Generic;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Runs one model of a pipeline on a <see cref="Worker"/>.
    /// </summary>
    public abstract class ModelRunner : IDisposable {

        /// <summary>
        /// The model with its weights in memory, or null for a model in a <see cref="ModelFile"/>.
        /// </summary>
        private readonly Model _model;

        /// <summary>
        /// The open file of the model, or null for a model in memory. The runner disposes it.
        /// </summary>
        private readonly ModelFile _file;

        protected IReadOnlyList<Model.Input> Inputs => _file?.Inputs ?? _model.inputs;
        protected IReadOnlyList<Model.Output> Outputs => _file?.Outputs ?? _model.outputs;

        /// <summary>
        /// The worker of the model. With <see cref="Offload"/>, getting it moves the model to the GPU.
        /// </summary>
        protected Worker Worker {
            get {
                if (_worker == null) {
                    Offload?.MoveToGpu(this);
                    _worker = CreateWorker();
                }
                return _worker;
            }
        }
        private Worker _worker;
        private readonly BackendType _backend;

        /// <summary>
        /// Keeps one model of a pipeline on the GPU at a time, or null to keep this model on the GPU.
        /// </summary>
        internal ModelOffload Offload { get; set; }

        /// <summary>
        /// The number of layers that an async run schedules before it yields to the next frame.
        /// </summary>
        private readonly int _layersPerFrame;

        protected ModelRunner(Model model, BackendType backend, int layersPerFrame) {
            _model = model ?? throw new ArgumentNullException(nameof(model));
            _backend = backend;
            _layersPerFrame = layersPerFrame;
            _worker = CreateWorker();
        }

        /// <summary>
        /// A runner whose weights stay in <paramref name="file"/> until its worker needs them. The runner disposes the file.
        /// </summary>
        protected ModelRunner(ModelFile file, BackendType backend, int layersPerFrame) {
            _file = file ?? throw new ArgumentNullException(nameof(file));
            _backend = backend;
            _layersPerFrame = layersPerFrame;
            _worker = CreateWorker();
        }

        /// <summary>
        /// Runs the model on the inputs that were set on <see cref="Worker"/>.
        /// With <paramref name="sync"/>, the returned task is complete when this method returns.
        /// </summary>
        protected async Task RunAsync(bool sync) {
            IEnumerator schedule = Worker.ScheduleIterable();
            int i = 0;
            while (schedule.MoveNext()) {
                if (!sync && ++i % _layersPerFrame == 0) {
                    await Task.Yield();
                }
            }
        }

        /// <summary>
        /// Sets an input of the model. A disposed input has no data: the worker would read
        /// freed memory without an error, so this throws an <see cref="ObjectDisposedException"/>.
        /// </summary>
        protected void SetInput(string name, Tensor input) {
            if (input is null) {
                throw new ArgumentNullException(name);
            }
            Ops.ThrowIfDisposed(input);
            Worker.SetInput(name, input);
        }

        protected void SetInput(int index, Tensor input) {
            SetInput(Inputs[index].name, input);
        }

        /// <summary>
        /// Creates a worker whose weights are only on the GPU. A model in a file reads them from the file, or from its
        /// copy in RAM. An offloaded model in memory keeps them in RAM too, so it can create a worker again.
        /// </summary>
        private Worker CreateWorker() {
            if (_file != null) {
                return _file.CreateWorker(_backend);
            }
            return Offload != null ? new Worker(_model, _backend) : WorkerUtils.CreateWorkerWithWeightsOnGpu(_model, _backend);
        }

        /// <summary>
        /// Prepares the model for <see cref="ModelOffload"/>: frees its GPU memory, and keeps its weights in RAM or
        /// reads them from its file again. A model in memory always keeps them in RAM.
        /// </summary>
        internal void EnableOffload(ModelOffload offload, bool keepInRam) {
            MoveToCpu();
            Offload = offload;
            if (_file != null) {
                _file.KeepWeightsInMemory = keepInRam;
            }
        }

        /// <summary>
        /// Frees the GPU memory of the model. A model in memory moves its weights to RAM first.
        /// </summary>
        internal void MoveToCpu() {
            if (_worker == null) {
                return;
            }
            if (_file != null) {
                _worker.Dispose();
            } else {
                _worker.DisposeAndMoveWeightsToCpu();
            }
            _worker = null;
        }

        public virtual void Dispose() {
            _worker?.Dispose();
            _worker = null;
            _file?.Dispose();
        }
    }
}
