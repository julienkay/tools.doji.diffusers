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
        private ModelFile _file;

        protected IReadOnlyList<Model.Input> Inputs => _file?.Inputs ?? _model.inputs;
        protected IReadOnlyList<Model.Output> Outputs => _file?.Outputs ?? _model.outputs;

        /// <summary>
        /// The worker of the model, created when it is first needed, so that the weights go to the GPU only when the
        /// model runs. With model offload, getting it moves the model to the GPU.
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

        /// <summary>The backend that the worker runs on.</summary>
        protected BackendType Backend => _backend;

        /// <summary>
        /// The worker that streams the weights of a model in a file to the GPU, or null.
        /// </summary>
        private ModelFile.StreamingWorker _streaming;
        private bool _streamWeights;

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
        }

        /// <summary>
        /// A runner whose weights stay in <paramref name="file"/> until its worker needs them. The runner disposes the file.
        /// </summary>
        protected ModelRunner(ModelFile file, BackendType backend, int layersPerFrame) {
            _file = file ?? throw new ArgumentNullException(nameof(file));
            _backend = backend;
            _layersPerFrame = layersPerFrame;
        }

        /// <summary>
        /// A runner whose model file comes later from <see cref="SetModelFile"/>, before anything uses the model.
        /// </summary>
        protected ModelRunner(BackendType backend, int layersPerFrame) {
            _backend = backend;
            _layersPerFrame = layersPerFrame;
        }

        /// <summary>
        /// Sets the model file of a runner made without one. The runner disposes the file.
        /// </summary>
        protected void SetModelFile(ModelFile file) {
            if (_file != null || _model != null) {
                throw new InvalidOperationException($"This {GetType().Name} has its model already.");
            }
            _file = file ?? throw new ArgumentNullException(nameof(file));
        }

        /// <summary>
        /// The graph edits of sentis-utils that the runner applies to its model before it creates its first worker, or
        /// null for none. They change the model in place: a model passed to the runner can then not be saved with
        /// <c>ModelWriter</c>.
        /// </summary>
        protected virtual ModelOptimizations Optimizations => null;
        private bool _optimized;

        /// <summary>Whether the runner has its model.</summary>
        protected bool HasModel => _file != null || _model != null;

        /// <summary>
        /// Runs the model on the inputs that were set on <see cref="Worker"/>.
        /// With <paramref name="sync"/>, the returned task is complete when this method returns.
        /// </summary>
        protected async Task RunAsync(bool sync) {
            Worker worker = Worker;
            IEnumerator schedule = _streaming?.ScheduleIterable() ?? worker.ScheduleIterable();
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
            if (!HasModel) {
                throw new InvalidOperationException($"This {GetType().Name} has no model yet. Pass it to its pipeline, which builds it.");
            }
            if (!_optimized) {
                _optimized = true;
                ModelOptimizations optimizations = Optimizations;
                if (optimizations != null) {
                    if (_file != null) {
                        _file.Optimize(optimizations);
                    } else {
                        optimizations.Apply(_model);
                    }
                }
            }
            if (_file != null && _streamWeights) {
                _streaming = _file.CreateStreamingWorker();
                return _streaming.Worker;
            }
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
            _streamWeights = false;
            if (_file != null) {
                _file.KeepWeightsInMemory = keepInRam;
            }
        }

        /// <summary>
        /// Prepares the model for <see cref="ModelOffload"/>, and streams its weights to the GPU layer by layer while
        /// it runs. A model in memory, or on another backend than <see cref="BackendType.GPUCompute"/>, moves to the
        /// GPU as a whole.
        /// </summary>
        internal void EnableSequentialOffload(ModelOffload offload, bool keepInRam) {
            EnableOffload(offload, keepInRam);
            _streamWeights = _file != null && _backend == BackendType.GPUCompute;
        }

        /// <summary>
        /// Runs the attention of the model with a flash attention kernel, as <see cref="Attention.UseFlashAttention"/>
        /// does. The model moves to the GPU again when it next runs.
        /// </summary>
        internal void UseFlashAttention() {
            MoveToCpu();
            if (_file != null) {
                _file.UseFlashAttention();
            } else {
                Attention.UseFlashAttention(_model);
            }
        }

        /// <summary>
        /// Slices the attention of the model, as <see cref="Attention.Slice"/> does. The model moves to the GPU again
        /// when it next runs.
        /// </summary>
        internal void SliceAttention(long maxScoreBytes) {
            MoveToCpu();
            if (_file != null) {
                _file.SliceAttention(maxScoreBytes);
            } else {
                Attention.Slice(_model, maxScoreBytes);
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
                DisposeWorker();
            } else {
                _worker.DisposeAndMoveWeightsToCpu();
                _worker = null;
            }
        }

        private void DisposeWorker() {
            if (_streaming != null) {
                _streaming.Dispose();
            } else {
                _worker?.Dispose();
            }
            _streaming = null;
            _worker = null;
        }

        public virtual void Dispose() {
            DisposeWorker();
            _file?.Dispose();
        }
    }
}
