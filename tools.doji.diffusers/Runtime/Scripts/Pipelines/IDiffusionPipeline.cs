using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// What all pipelines have: the model and the memory options.
    /// </summary>
    public interface IDiffusionPipeline : IDisposable {

        /// <summary>The repo id of the model, for example <c>julienkay/sd-turbo</c>.</summary>
        string ModelId { get; }

        /// <inheritdoc cref="DiffusionPipeline.EnableModelCpuOffload"/>
        void EnableModelCpuOffload(bool keepInRam = false);

        /// <inheritdoc cref="DiffusionPipeline.EnableSequentialCpuOffload"/>
        void EnableSequentialCpuOffload(bool keepInRam = false);

        /// <inheritdoc cref="DiffusionPipeline.EnableAttentionSlicing"/>
        void EnableAttentionSlicing(long maxScoreBytes = Attention.DefaultSliceBytes);

        /// <inheritdoc cref="DiffusionPipeline.EnableFlashAttention"/>
        void EnableFlashAttention();

        /// <inheritdoc cref="DiffusionPipeline.EnableVaeTiling"/>
        void EnableVaeTiling();
    }

    /// <summary>
    /// A text-to-image pipeline, as <see cref="AutoPipelineForText2Image"/> loads it. Each takes
    /// <see cref="Text2ImageParameters"/>, and its own parameters class through its typed <c>Generate</c>.
    /// </summary>
    public interface IText2ImagePipeline : IDiffusionPipeline {

        /// <summary>Runs the pipeline on the main thread and returns when it is done.</summary>
        ImagePipelineOutput Generate(Text2ImageParameters parameters);

        /// <summary>Runs the pipeline over several frames: the main thread goes on while the models run.</summary>
        Task<ImagePipelineOutput> GenerateAsync(Text2ImageParameters parameters);
    }

    /// <summary>
    /// An image-to-image pipeline, as <see cref="AutoPipelineForImage2Image"/> loads it. Each takes
    /// <see cref="Image2ImageParameters"/>, and its own parameters class through its typed <c>Generate</c>.
    /// </summary>
    public interface IImage2ImagePipeline : IDiffusionPipeline {

        /// <inheritdoc cref="IText2ImagePipeline.Generate"/>
        ImagePipelineOutput Generate(Image2ImageParameters parameters);

        /// <inheritdoc cref="IText2ImagePipeline.GenerateAsync"/>
        Task<ImagePipelineOutput> GenerateAsync(Image2ImageParameters parameters);
    }

    /// <summary>
    /// A parameters class with an input image.
    /// </summary>
    internal interface IImageParameters {
        PipelineImageInput Image { get; }
    }
}
