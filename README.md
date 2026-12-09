# Diffusers

A Unity port of Hugging Face [diffusers](https://github.com/huggingface/diffusers). Generate images with Stable Diffusion, SDXL and FLUX, draw pixel art with RD Flow 64, and estimate depth with Marigold, on-device with Unity Inference Engine.

[OpenUPM](https://openupm.com/packages/tools.doji.diffusers/) · [Documentation](https://docs.doji-tech.com/tools.doji.diffusers/) · [Changelog](tools.doji.diffusers/CHANGELOG.md) · [Discussion](https://discussions.unity.com/t/stable-diffusion-diffusers-transformers-package/332701) · [More packages](https://www.doji-tech.com/)

![Five images generated with FLUX.3 [klein] in Unity](docs/images/flux3-klein-gallery.webp)

<sub>FLUX.3 [klein], 1024 × 1024, 16 steps. Generated in Unity on an RTX 3060.</sub>

## Installation

<details>
<summary>Install from OpenUPM</summary>

1. In **Edit > Project Settings > Package Manager**, add a scoped registry:
   - Name: `OpenUPM`
   - URL: `https://package.openupm.com`
   - Scope: `tools.doji`
2. In **Window > Package Manager**, open **My Registries** and install **Diffusers**.

Or, with the [OpenUPM CLI](https://openupm.com/docs/getting-started-cli.html): `openupm add tools.doji.diffusers`

</details>

## Usage

```csharp
using Doji.AI.Diffusers;

using var pipe = await Flux3KleinPipeline.FromSingleFileAsync("AtomicChat/FLUX-3-Image-Klein-GGUF",
    "FLUX-3-Image-Klein-Q8_0.gguf", "text_encoders/Qwen3-VL-4B-Instruct-Q8_0.gguf", "vae/ae.safetensors");
pipe.EnableModelCpuOffload();

using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = "Stylized low-poly village at dusk, warm lit windows, a stone bridge over a river",
});
output.SaveAsPng("village.png");
```

Models come from the Hugging Face Hub. In the Editor, [AI Model Hub](https://docs.doji-tech.com/tools.doji.model-hub/) downloads them on first use. [Loading models](docs/manual/loading-models.md) covers pipeline repositories, single-file checkpoints and GGUF files. [Models](docs/models/index.md) shows the tested models and their best settings.

## More than text to image

![A canny edge map of the village, restyled by SDXL with ControlNet as a watercolor and as a winter scene](docs/images/sdxl-controlnet-canny.webp)

<sub>SDXL with ControlNet keeps the edges of an image and changes everything else.</sub>

![The village and its Marigold depth map and uncertainty](docs/images/marigold-depth.webp)

<sub>Marigold estimates depth, and its uncertainty from an ensemble of five predictions.</sub>

![Four pixel-art chef cats with transparent backgrounds, and four mountain lakes at sunset](docs/images/rd-flow-64.webp)

<sub>RD Flow 64 draws 64 × 64 pixel art with a palette and real transparency. See [RD Flow 64](docs/models/rd-flow-64.md).</sub>

## Performance

For example, square FLUX.3 [klein] images on an RTX 3060 12 GB, with Q8_0 weights, 16 steps and flash attention. CPU offload (`EnableModelCpuOffload`) keeps only the active model on the GPU, which halves the memory it needs.

| Size | CPU offload | Time per image | GPU memory |
|---|:-:|--:|--:|
| 512 px | | 36–48 s | 11.0 GB |
| 512 px | ✓ | 47 s | 5.5 GB |
| 768 px | ✓ | 95 s | 5.8 GB |
| 1024 px | ✓ | 172 s | 7.3–8.3 GB |

<sub>Unity 6000.3.8f1, Direct3D 11, Inference Engine 2.6.1, November 2026. GPU memory is the peak above idle.</sub>

## Development

Open `projects/Diffusers` in Unity. It references the package in `tools.doji.diffusers/`, and its EditMode tests compare each pipeline with diffusers on tiny models. The Python scripts in `tools/` export models and generate the reference data.

## Acknowledgements

- [Hugging Face diffusers](https://github.com/huggingface/diffusers), whose pipelines, schedulers and API this package follows. See [Third Party Notices](tools.doji.diffusers/Third%20Party%20Notices.md).
- The model authors: [Stability AI](https://huggingface.co/stabilityai) for Stable Diffusion, [Black Forest Labs](https://huggingface.co/black-forest-labs) for FLUX, [Lvmin Zhang](https://github.com/lllyasviel/ControlNet) for ControlNet, [PRS-ETH](https://github.com/prs-eth/Marigold) for Marigold, and [Retro Diffusion](https://huggingface.co/Retro-Diffusion) for RD Flow 64.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for the GGUF format, and [Unsloth](https://huggingface.co/unsloth) and [AtomicChat](https://huggingface.co/AtomicChat) for their quantized FLUX models.

---

<sub>Made by [Doji Technologies](https://www.doji-tech.com/)</sub>
