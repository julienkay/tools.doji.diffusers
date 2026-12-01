using Doji.AI.Transformers;
using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// A pipeline that takes <typeparamref name="TParameters"/> and returns <typeparamref name="TOutput"/>. Each
    /// pipeline implements <see cref="RunAsync"/> once: <see cref="Generate"/> runs it on the main thread and
    /// returns when it is done, <see cref="GenerateAsync"/> runs it over several frames.
    /// </summary>
    public abstract class DiffusionPipeline<TParameters, TOutput> : DiffusionPipeline
        where TParameters : PipelineParameters, new()
        where TOutput : PipelineOutput {

        protected DiffusionPipeline(
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            CLIPTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            BackendType backend,
            VaeEncoder vaeEncoder = null) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend, vaeEncoder) { }

        /// <inheritdoc cref="DiffusionPipeline(DiffusionPipeline)"/>
        internal DiffusionPipeline(DiffusionPipeline pipe) : base(pipe) { }

        /// <summary>
        /// The defaults of this pipeline: the values that it uses for the parameters left null.
        /// </summary>
        public abstract TParameters GetDefaultParameters();

        /// <summary>
        /// The parameters of the current run, with the defaults filled in.
        /// </summary>
        protected TParameters Parameters => (TParameters)_parameters;

        /// <summary>
        /// Runs the pipeline on the main thread and returns when it is done.
        /// </summary>
        /// <param name="parameters">The parameters of the run. The pipeline does not change them.</param>
        public TOutput Generate(TParameters parameters) {
            return SyncTask.Run(GenerateAsync(parameters, sync: true));
        }

        /// <summary>
        /// Runs the pipeline over several frames: the main thread goes on while the models run.
        /// </summary>
        /// <param name="parameters">The parameters of the run. The pipeline does not change them.</param>
        public Task<TOutput> GenerateAsync(TParameters parameters) {
            return GenerateAsync(parameters, sync: false);
        }

        /// <summary>
        /// Runs the pipeline with <paramref name="parameters"/> of <typeparamref name="TParameters"/> or of a base
        /// class. With <paramref name="sync"/>, the returned task is complete when this method returns.
        /// </summary>
        private protected Task<TOutput> GenerateAsync(PipelineParameters parameters, bool sync) {
            if (parameters == null) {
                throw new ArgumentNullException(nameof(parameters));
            }
            if (!parameters.GetType().IsAssignableFrom(typeof(TParameters))) {
                throw new ArgumentException($"{GetType().Name} takes {typeof(TParameters).Name}, not {parameters.GetType().Name}.", nameof(parameters));
            }
            var copy = new TParameters();
            copy.FillFrom(parameters);
            InitGenerate(copy, GetDefaultParameters());
            return RunAsync(sync);
        }

        /// <summary>
        /// The steps of the pipeline, on <see cref="Parameters"/>. With <paramref name="sync"/>, the returned task is
        /// complete when this method returns.
        /// </summary>
        protected abstract Task<TOutput> RunAsync(bool sync);

        /// <summary>
        /// The metadata of the current run.
        /// </summary>
        private protected Metadata CreateMetadata() => CreateMetadata<TParameters>();
    }
}
