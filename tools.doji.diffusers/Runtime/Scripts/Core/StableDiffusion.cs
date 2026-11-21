using Doji.Downloads;
using System;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Profiling;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// This class wraps various <see cref="DiffusionPipeline"/>s.
    /// It provides a higher level API than the pipeline classes, making it more convenient
    /// to use especially for getting started with doing simple generations.
    /// - you don't have to deal with Tensors, the API uses RenderTexture/Texture2D objects
    /// to return results and sometimes to take image inputs
    /// - You can use txt2img, img2img, etc. and don't need to handle individual pipelines
    /// For more control you can still use a pipeline directly
    /// (use <see cref="DiffusionPipeline.FromPretrainedAsync"/>)
    /// </summary>
    /// <remarks>
    /// Models are delivered by AI Model Hub. Create instances with <see cref="FromPretrainedAsync"/>,
    /// which works on every platform. The constructors load without waiting and work in the Editor
    /// and for bundled or already downloaded models on desktop and iOS.
    /// </remarks>
    public class StableDiffusion : IDisposable {

        /// <summary>
        /// The model <see cref="FromPretrainedAsync"/> loads when none is given.
        /// </summary>
        public const string DefaultModel = "julienkay/sd-turbo";

        /// <summary>
        /// The Hugging Face repo id of the model, for example <c>julienkay/sd-turbo</c>.
        /// </summary>
        public string ModelId { get; }

        public BackendType Backend { get; }

        private DiffusionPipeline _txt2img;
        private IImg2ImgPipeline _img2img;
        public RenderTexture Result;

        private const int WIDTH = 512;
        private const int HEIGHT = 512;

        public StableDiffusion(string modelId, BackendType backend = BackendType.GPUCompute)
            : this(modelId ?? throw new ArgumentNullException(nameof(modelId)), backend, DiffusionPipeline.FromPretrainedImg2Img(modelId, backend)) { }

        private StableDiffusion(string modelId, BackendType backend, DiffusionPipeline img2img) {
            ModelId = modelId;
            Backend = backend;
            Initialize(img2img);
        }

        /// <summary>
        /// Loads a model for txt2img and img2img generation. Works on every platform:
        /// models that the project downloads at runtime are fetched on first use.
        /// </summary>
        /// <param name="modelId">The model id, for example <c>julienkay/sd-turbo</c>. Null for <see cref="DefaultModel"/>.</param>
        public static async Task<StableDiffusion> FromPretrainedAsync(
            string modelId = null,
            BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null,
            CancellationToken cancellationToken = default)
        {
            modelId ??= DefaultModel;
            var img2img = await DiffusionPipeline.FromPretrainedImg2ImgAsync(modelId, backend, progress, cancellationToken);
            return new StableDiffusion(modelId, backend, img2img);
        }

        /// <summary>
        /// Sets up the txt2img pipeline from an img2img pipeline, which shares all its components.
        /// </summary>
        private void Initialize(DiffusionPipeline img2img) {
            _img2img = (IImg2ImgPipeline)img2img;
            _txt2img = (DiffusionPipeline)img2img.As<ITxt2ImgPipeline>();
            if (Result == null) {
                Result = new RenderTexture(WIDTH, HEIGHT, 0, RenderTextureFormat.ARGB32);
            }
        }

        /// <summary>
        /// txt2img generation
        /// </summary>
        public Metadata Imagine(string prompt, int width, int height, int numInferenceSteps = 50, float guidanceScale = 7.5f, string negativePrompt = null) {
            Result.name = prompt;

            Profiler.BeginSample("StableDiffusion.Imagine");
            var image = _txt2img.Generate(
                prompt,
                width: width,
                height: height,
                numInferenceSteps: numInferenceSteps,
                guidanceScale: guidanceScale,
                negativePrompt: negativePrompt
            );
            Profiler.EndSample();

            Profiler.BeginSample("Convert to RenderTexture");
            TextureConverter.RenderToTexture(image, Result);
            Profiler.EndSample();

            return _txt2img.GetMetadata();
        }

        public async Task<Metadata> ImagineAsync(string prompt, int width, int height, int numInferenceSteps = 50, float guidanceScale = 7.5f, string negativePrompt = null) {
            Result.name = prompt;
            var image = await _txt2img.GenerateAsync(
                prompt,
                width: width,
                height: height,
                numInferenceSteps: numInferenceSteps,
                guidanceScale: guidanceScale,
                negativePrompt: negativePrompt
            );
            TextureConverter.RenderToTexture(image, Result);
            return _txt2img.GetMetadata();
        }

        /// <summary>
        /// img2img generation
        /// </summary>
        public Metadata Imagine(string prompt, Texture2D inputTexture, int numInferenceSteps = 50, float guidanceScale = 7.5f, string negativePrompt = null, float strength = 0.8f) {
            Result.name = prompt;
            using var input = TextureConverter.ToTensor(inputTexture);

            Profiler.BeginSample("StableDiffusion.Imagine");
            var image = _img2img.Generate(
                prompt: prompt,
                image: input,
                numInferenceSteps: numInferenceSteps,
                guidanceScale: guidanceScale,
                negativePrompt: negativePrompt,
                strength: strength
            );
            Profiler.EndSample();

            Profiler.BeginSample("Convert to RenderTexture");
            TextureConverter.RenderToTexture(image, Result);
            Profiler.EndSample();

            return _img2img.GetMetadata();
        }

        public void Dispose() {
            _txt2img?.Dispose();
            _img2img?.Dispose();
            if (Result != null) {
                Result.Release();
            }
        }
    }
}
