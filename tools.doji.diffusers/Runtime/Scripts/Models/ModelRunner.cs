using System;
using System.Collections;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Runs one model of a pipeline on a <see cref="Worker"/>.
    /// </summary>
    public abstract class ModelRunner : IDisposable {

        protected Model Model { get; }

        /// <summary>
        /// The worker of the model. With <see cref="Offload"/>, getting it moves the model to the GPU.
        /// </summary>
        protected Worker Worker {
            get {
                if (_worker == null) {
                    Offload?.MoveToGpu(this);
                    // An offloaded model keeps its weights in RAM too, so moving it back to RAM is free.
                    _worker = Offload != null ? new Worker(Model, _backend) : WorkerUtils.CreateWorkerWithWeightsOnGpu(Model, _backend);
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
            Model = model ?? throw new ArgumentNullException(nameof(model));
            _backend = backend;
            // Frees the CPU copy of the weights on the GPU, so a pipeline does not hold its models in RAM.
            _worker = WorkerUtils.CreateWorkerWithWeightsOnGpu(Model, backend);
            _layersPerFrame = layersPerFrame;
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
            SetInput(Model.inputs[index].name, input);
        }

        /// <summary>
        /// Moves the weights of the model from the GPU to RAM and frees the worker's GPU memory.
        /// </summary>
        internal void MoveToCpu() {
            _worker?.DisposeAndMoveWeightsToCpu();
            _worker = null;
        }

        public virtual void Dispose() {
            _worker?.Dispose();
            _worker = null;
        }
    }
}
