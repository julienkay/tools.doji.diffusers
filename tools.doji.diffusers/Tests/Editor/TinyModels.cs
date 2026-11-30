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
        public const string SD = "julienkay/tiny-stable-diffusion-1-pipe-onnx";

        /// <summary>
        /// Stable Diffusion 2.x: the dummy components of diffusers' tests/pipelines/stable_diffusion_2/test_stable_diffusion.py.
        /// </summary>
        public const string SD2 = "julienkay/tiny-stable-diffusion-2-pipe-onnx";

        /// <summary>
        /// Stable Diffusion XL: the dummy components of diffusers' tests/pipelines/stable_diffusion_xl/test_stable_diffusion_xl.py.
        /// </summary>
        public const string SDXL = "julienkay/tiny-stable-diffusion-xl-pipe-onnx";

        /// <summary>
        /// <see cref="SDXL"/> as one checkpoint file with the tensor names of Stability AI, with the configs and
        /// tokenizers of diffusers. tools/tiny_pipelines/make_tiny_sdxl_single_file.py makes it.
        /// </summary>
        public const string SDXLSingleFile = "julienkay/tiny-stable-diffusion-xl-pipe-single-file";
        public const string SDXLSingleFileName = "tiny-sdxl.safetensors";

        /// <summary>
        /// FLUX.2 [klein]: the dummy components of diffusers' tests/pipelines/flux2/test_pipeline_flux2_klein.py,
        /// with the tokenizer of black-forest-labs/FLUX.2-klein-4B.
        /// </summary>
        public const string Flux2Klein = "julienkay/tiny-flux2-klein-pipe-onnx";

        /// <summary>
        /// GGUF files of FLUX.2 [klein]: the transformer of <see cref="Flux2Klein"/> with the tensor names of Black
        /// Forest Labs, and a tiny random Qwen3 text encoder with the tensor names of llama.cpp, each in F32 and Q8_0.
        /// tools/tiny_pipelines/make_tiny_gguf.py makes them.
        /// </summary>
        public const string Flux2KleinGguf = "julienkay/tiny-flux2-klein-pipe-gguf";
        public const string Flux3KleinGguf = "julienkay/tiny-flux3-klein-pipe-gguf";

        /// <summary>
        /// Marigold depth: the dummy components of diffusers' tests/pipelines/marigold/test_marigold_depth.py, in
        /// diffusers' own format (.safetensors). tools/tiny_pipelines/make_tiny_safetensors.py makes it.
        /// </summary>
        public static string Marigold => Local("julienkay/tiny-marigold-depth-pipe", "marigold");

        /// <summary>
        /// Stable Diffusion XL with ControlNet: the dummy components of diffusers'
        /// tests/pipelines/controlnet/test_controlnet_sdxl.py without the ControlNet, in diffusers' own format.
        /// tools/tiny_pipelines/make_tiny_safetensors.py makes it.
        /// </summary>
        public static string SDXLControlNet => Local("julienkay/tiny-stable-diffusion-xl-controlnet-pipe", "sdxl_controlnet");

        /// <summary>
        /// The ControlNet of <see cref="SDXLControlNet"/>, with random zero convolutions.
        /// </summary>
        public static string SDXLControlNetModel => Local("julienkay/tiny-controlnet-sdxl", "sdxl_controlnet_model");

        /// <summary>
        /// The folder <paramref name="folder"/> in the folder that the environment variable DOJI_TINY_SAFETENSORS sets,
        /// where make_tiny_safetensors.py saved the pipelines; otherwise the repository <paramref name="repo"/>.
        /// </summary>
        private static string Local(string repo, string folder) {
            string root = System.Environment.GetEnvironmentVariable("DOJI_TINY_SAFETENSORS");
            return string.IsNullOrEmpty(root) ? repo : System.IO.Path.Combine(root, folder);
        }

        /// <summary>
        /// The prompt of the official diffusers tests.
        /// </summary>
        public const string Prompt = "A painting of a squirrel eating a burger";
    }
}
