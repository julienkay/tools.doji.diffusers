namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Tiny pipelines with random weights, for regression tests against the official diffusers library.
    /// Each one is made of the dummy components of an official diffusers fast test, exported to ONNX.
    /// The companion project's model-hub manifest pins their revisions.
    /// tools/tiny_pipelines/make_tiny_pipelines.py makes them and writes the reference data in Resources.
    /// </summary>
    public static class TinyModels {

        /// <summary>
        /// Stable Diffusion 1.x: the dummy components of diffusers' tests/pipelines/stable_diffusion/test_stable_diffusion.py.
        /// </summary>
        public static readonly DiffusionModel SD = "julienkay/tiny-stable-diffusion-1-pipe-onnx";

        /// <summary>
        /// Stable Diffusion 2.x: the dummy components of diffusers' tests/pipelines/stable_diffusion_2/test_stable_diffusion.py.
        /// </summary>
        public static readonly DiffusionModel SD2 = "julienkay/tiny-stable-diffusion-2-pipe-onnx";

        /// <summary>
        /// Stable Diffusion XL: the dummy components of diffusers' tests/pipelines/stable_diffusion_xl/test_stable_diffusion_xl.py.
        /// </summary>
        public static readonly DiffusionModel SDXL = "julienkay/tiny-stable-diffusion-xl-pipe-onnx";

        /// <summary>
        /// FLUX.2 [klein]: the dummy components of diffusers' tests/pipelines/flux2/test_pipeline_flux2_klein.py,
        /// with the tokenizer of black-forest-labs/FLUX.2-klein-4B.
        /// </summary>
        public static readonly DiffusionModel Flux2Klein = "julienkay/tiny-flux2-klein-pipe-onnx";

        /// <summary>
        /// The prompt of the official diffusers tests.
        /// </summary>
        public const string Prompt = "A painting of a squirrel eating a burger";
    }
}
