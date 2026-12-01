using Doji.Downloads;
using System;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Loads the text-to-image pipeline of a model, like diffusers' <c>AutoPipelineForText2Image</c>: the class comes
    /// from the <c>model_index.json</c> of the model.
    /// </summary>
    public static class AutoPipelineForText2Image {

        /// <summary>
        /// Loads the text-to-image pipeline of <paramref name="model"/>. Works on every platform: models that the
        /// project downloads at runtime are fetched on first use.
        /// </summary>
        /// <param name="model">The repo id of the model, for example <c>julienkay/sd-turbo</c>.</param>
        public static async Task<IText2ImagePipeline> FromPretrainedAsync(string model, BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return Expect<IText2ImagePipeline>(await DiffusionPipeline.LoadAsync(model, img2img: false, sync: false, backend, progress, cancellationToken));
        }

        /// <summary>
        /// Loads the text-to-image pipeline of <paramref name="model"/> without waiting. Works in the Editor, and in
        /// players for bundled or already downloaded models on Windows, macOS, Linux, and iOS. Elsewhere use
        /// <see cref="FromPretrainedAsync"/>.
        /// </summary>
        /// <param name="model">The repo id of the model, for example <c>julienkay/sd-turbo</c>.</param>
        public static IText2ImagePipeline FromPretrained(string model, BackendType backend = BackendType.GPUCompute) {
            return Expect<IText2ImagePipeline>(SyncTask.Run(DiffusionPipeline.LoadAsync(model, img2img: false, sync: true, backend, null, default)));
        }

        /// <summary>
        /// The text-to-image pipeline with the models of <paramref name="pipe"/>, like diffusers' <c>from_pipe</c>.
        /// It loads nothing. The models belong to <paramref name="pipe"/>: dispose the new pipeline first. A
        /// text-to-image pipeline is returned as it is.
        /// </summary>
        public static IText2ImagePipeline FromPipe(IDiffusionPipeline pipe) {
            return pipe switch {
                IText2ImagePipeline text2Image => text2Image,
                StableDiffusionImg2ImgPipeline p => new StableDiffusionPipeline(p),
                StableDiffusionXLImg2ImgPipeline p => new StableDiffusionXLPipeline(p),
                null => throw new ArgumentNullException(nameof(pipe)),
                _ => throw new NotSupportedException($"{pipe.GetType().Name} has no text-to-image pipeline."),
            };
        }

        /// <summary>
        /// <paramref name="pipe"/> as <typeparamref name="T"/>, or an exception that names the pipeline.
        /// </summary>
        internal static T Expect<T>(DiffusionPipeline pipe) where T : class, IDiffusionPipeline {
            if (pipe is T expected) {
                return expected;
            }
            string name = pipe.GetType().Name;
            pipe.Dispose();
            throw new NotSupportedException($"{name} is not a {typeof(T).Name}.");
        }
    }

    /// <summary>
    /// Loads the image-to-image pipeline of a model, like diffusers' <c>AutoPipelineForImage2Image</c>: the class comes
    /// from the <c>model_index.json</c> of the model.
    /// </summary>
    public static class AutoPipelineForImage2Image {

        /// <inheritdoc cref="AutoPipelineForText2Image.FromPretrainedAsync"/>
        public static async Task<IImage2ImagePipeline> FromPretrainedAsync(string model, BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            return AutoPipelineForText2Image.Expect<IImage2ImagePipeline>(await DiffusionPipeline.LoadAsync(model, img2img: true, sync: false, backend, progress, cancellationToken));
        }

        /// <inheritdoc cref="AutoPipelineForText2Image.FromPretrained"/>
        public static IImage2ImagePipeline FromPretrained(string model, BackendType backend = BackendType.GPUCompute) {
            return AutoPipelineForText2Image.Expect<IImage2ImagePipeline>(SyncTask.Run(DiffusionPipeline.LoadAsync(model, img2img: true, sync: true, backend, null, default)));
        }

        /// <summary>
        /// The image-to-image pipeline with the models of <paramref name="pipe"/>, like diffusers' <c>from_pipe</c>.
        /// It loads the VAE encoder without waiting, which belongs to the new pipeline. The other models belong to
        /// <paramref name="pipe"/>: dispose the new pipeline first. An image-to-image pipeline is returned as it is.
        /// </summary>
        public static IImage2ImagePipeline FromPipe(IDiffusionPipeline pipe) {
            return pipe switch {
                IImage2ImagePipeline image2Image => image2Image,
                StableDiffusionPipeline p => new StableDiffusionImg2ImgPipeline(p),
                StableDiffusionXLPipeline p => new StableDiffusionXLImg2ImgPipeline(p),
                null => throw new ArgumentNullException(nameof(pipe)),
                _ => throw new NotSupportedException($"{pipe.GetType().Name} has no image-to-image pipeline."),
            };
        }
    }
}
