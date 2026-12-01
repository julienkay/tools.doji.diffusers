# Diffusers

Diffusion models in Unity, on [Inference Engine](https://docs.unity3d.com/Packages/com.unity.ai.inference@latest): Stable Diffusion 1.5, 2.1 and XL, FLUX.2 and FLUX.3 [klein], ControlNet and Marigold depth. A C# port of Hugging Face [diffusers](https://github.com/huggingface/diffusers), with its class names and defaults.

[![OpenUPM](https://img.shields.io/npm/v/tools.doji.diffusers?label=openupm&registry_uri=https://package.openupm.com)](https://openupm.com/packages/tools.doji.diffusers/)
[![Unity 6000.3+](https://img.shields.io/badge/unity-6000.3%2B-222?logo=unity)](tools.doji.diffusers/package.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Documentation](https://img.shields.io/badge/docs-read-blue)](https://docs.doji-tech.com/tools.doji.diffusers/)
[![More packages](https://img.shields.io/badge/more%20packages-doji--tech.com-111)](https://www.doji-tech.com/)

> [!WARNING]
> Experimental. The API can change in each minor version until 1.0.

## Install

```sh
openupm add tools.doji.diffusers
```

Or add the scoped registry `https://package.openupm.com` with scope `tools.doji` in **Project Settings > Package Manager**, then add `tools.doji.diffusers` by name.

## Quick start

```csharp
using Doji.AI.Diffusers;

using var pipe = await AutoPipelineForText2Image.FromPretrainedAsync("julienkay/sd-turbo");
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = "a cat", NumInferenceSteps = 1, GuidanceScale = 0f,
});
Texture2D texture = output.ToTexture();
output.SaveAsPng("cat.png");  // with the parameters of the run in the file
```

In the Editor, the first load of a model asks [AI Model Hub](https://docs.doji-tech.com/tools.doji.model-hub/) to download it. See [Loading models](docs/manual/loading-models.md) for single-file checkpoints, GGUF files and runtime downloads. The package sample **Basic Stable Diffusion** shows text-to-image and image-to-image in a scene.

## Features

- **Text to image:** SD 1.5, SD 2.1, SD-Turbo, SDXL, SDXL-Turbo, SDXL fine-tunes, FLUX.2 [klein], FLUX.3 [klein].
- **Image to image:** SD, SDXL.
- **ControlNet:** SDXL.
- **Depth:** Marigold.
- **Files:** `.sentis`, ONNX, diffusers `.safetensors`, single-file checkpoints, GGUF.
- **Schedulers:** PNDM, DDIM, Euler, Euler Ancestral, LCM, Flow Match Euler.
- **Memory:** model and sequential CPU offload, attention slicing, flash attention, VAE tiling.
- **Runs:** batches of prompts, images per prompt, async generation, PNG files with the parameters of the run.

Not yet: inpainting, upscaling, LoRA.

## Performance

FLUX.3 [klein] from the Q8_0 files of `AtomicChat/FLUX-3-Image-Klein-GGUF`, 16 steps, one image after the load. All runs use `EnableFlashAttention`; offload is `EnableModelCpuOffload`. GPU memory is the nvidia-smi peak above idle. Measured 2026-11-30 on an RTX 3060 12 GB, Unity 6000.3.8f1, Direct3D 11, Inference Engine 2.6.1.

| Size | Offload | Time | GPU memory |
|---|---|---|---|
| 512² | no | 36–48 s | 11.0 GB |
| 512² | yes | 47 s | 5.5 GB |
| 768² | yes | 95 s | 5.8 GB |
| 1024² | yes | 172 s | 7.3–8.3 GB |

## Repository

- [`tools.doji.diffusers/`](tools.doji.diffusers): the UPM package.
- [`projects/Diffusers/`](projects/Diffusers): the companion Unity project. Open, test and build from here.
- [`tools/`](tools): Python scripts that export models and make test reference data.
- [`docs/`](docs): user documentation (DocFX).
- [`internal-docs/`](internal-docs): maintainer notes.

[Changelog](tools.doji.diffusers/CHANGELOG.md) · [Questions and feedback](https://discussions.unity.com/t/stable-diffusion-diffusers-transformers-package/332701) · Review the license of each model on Hugging Face before you use it.

---

<sub>Made by [Doji Technologies](https://www.doji-tech.com/). More Unity packages at [doji-tech.com](https://www.doji-tech.com/).</sub>
