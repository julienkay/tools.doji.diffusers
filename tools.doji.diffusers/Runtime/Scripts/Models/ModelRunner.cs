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
        protected Worker Worker { get; }

        /// <summary>
        /// The number of layers that an async run schedules before it yields to the next frame.
        /// </summary>
        private readonly int _layersPerFrame;

        protected ModelRunner(Model model, BackendType backend, int layersPerFrame) {
            Model = model ?? throw new ArgumentNullException(nameof(model));
            Worker = new Worker(Model, backend);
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
        /// Waits for a task that <see cref="RunAsync(bool)"/> ran synchronously.
        /// </summary>
        protected static T Complete<T>(Task<T> task) {
            if (!task.IsCompleted) {
                throw new InvalidOperationException("A synchronous run had to wait.");
            }
            return task.GetAwaiter().GetResult();
        }

        public virtual void Dispose() {
            Worker.Dispose();
        }
    }
}
