namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Tiny pipelines with random weights, for regression tests against the official diffusers library.
    /// The companion project's model-hub manifest pins their revisions.
    /// tools/tiny_pipelines/make_tiny_pipelines.py writes the reference data in Resources.
    /// </summary>
    public static class TinyModels {

        /// <summary>
        /// Stable Diffusion 1.x shape. The official ONNX test pipeline of diffusers'
        /// OnnxStableDiffusionPipelineFastTests.
        /// </summary>
        public static readonly DiffusionModel SD = "hf-internal-testing/tiny-random-OnnxStableDiffusionPipeline";

        /// <summary>
        /// Stable Diffusion 2.x shape: the dummy components of diffusers' StableDiffusion2PipelineFastTests,
        /// exported to ONNX with optimum.
        /// </summary>
        public static readonly DiffusionModel SD2 = "julienkay/tiny-stable-diffusion-2-pipe-onnx";

        /// <summary>
        /// Stable Diffusion XL shape. The official tiny SDXL test pipeline, which includes ONNX exports.
        /// </summary>
        public static readonly DiffusionModel SDXL = "hf-internal-testing/tiny-stable-diffusion-xl-pipe";

        /// <summary>
        /// The prompt of the official diffusers tests.
        /// </summary>
        public const string Prompt = "A painting of a squirrel eating a burger";
    }
}
