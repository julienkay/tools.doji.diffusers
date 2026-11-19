> 🚧 Experimental! – This package is in an early, exploratory stage and not production-ready. Expect sharp edges, breaking changes, and general chaos.

<a href="https://www.doji-tech.com/">
  <img src="https://www.doji-tech.com/assets/favicon.ico" alt="doji logo" title="Doji" align="right" height="70" />
</a>

# Diffusers
A Unity package to run pretrained diffusion models with Unity Sentis

[OpenUPM] · [Documentation (coming soon)] · [Feedback/Questions]

## About

This is essentially a port of Hugging Face’s [diffusers] library.

As of today only a limited number of pipelines and schedulers are supported (see below).

### Installation

<details>
  <summary> via OpenUPM </summary>
  
 1. In `Edit -> Project Settings -> Package Manager`, add a new scoped registry:

        Name: Doji
        URL: https://package.openupm.com
        Scope(s): tools.doji
 
  4. In the Package Manager install `tools.doji.diffusers` either by name or select it in the list under `Package Manager -> My Registries`

</details>

### Models

Models are delivered by [AI Model Hub] (`tools.doji.model-hub`), which is installed with this package.

- The package manifest (`model-hub-manifest.json`) declares the default model, [julienkay/sd-turbo]. After installing, AI Model Hub asks once to download it. You can also open `Window > AI Model Hub`.
- To use another model, add it to the project's manifest in `Project Settings > Doji > AI > AI Model Hub` and download it there. List the files the pipeline reads: `model_index.json`, `scheduler/scheduler_config.json`, the `tokenizer/` files, and the `.onnx` files of `text_encoder`, `unet`, `vae_decoder` and (for img2img) `vae_encoder`. SDXL models also need `tokenizer_2/` and `text_encoder_2/`. Configs such as `unet/config.json` are read when listed.
- Builds bundle the models, or download them at runtime, as the AI Model Hub project settings say.

Review each model's license on Hugging Face before you use it.

### Usage

```csharp
using Doji.AI.Diffusers;

// Works on every platform. Models set to download at runtime are fetched on first use.
var pipeline = await DiffusionPipeline.FromPretrainedAsync("julienkay/sd-turbo", progress: progress);
var image = await pipeline.GenerateAsync("a cat", numInferenceSteps: 1, guidanceScale: 0f);

// High-level wrapper with txt2img and img2img, rendering to a RenderTexture.
using var sd = await StableDiffusion.FromPretrainedAsync(DiffusionModel.SD_TURBO);
```

`FromPretrained` (without `Async`) loads without waiting. It works in the Editor and for bundled or already downloaded models on Windows, macOS, Linux and iOS.

### Features/Roadmap
Some things that might be worked on next are:
- [x] add/fix classifier-free guidance
- [ ] support more models
  - [x] SD 1.5
  - [x] SD 2.1
  - [x] SDXL
  - [x] SD-Turbo
  - [x] SDXL-Turbo
  - [ ] LoRA models
- [ ] more scheduler implementations
  - [x] PNDM
  - [x] DDIM
  - [x] EulerDiscrete
  - [x] EulerAncestralDiscrete
  - [ ] LCM
  - [ ] DDPM
  - [ ] KDPM2Discrete
  - [ ] KDPM2AncestralDiscrete
- [ ] more pipeline/model types
  - [x] txt2img
  - [x] img2img,
  - [ ] inpaint,
  - [ ] upscale,
  - [ ] depth2img
  - [ ] marigold
- [x] async pipeline methods (sliced inference)
- [ ] support multiple images per prompt
- [ ] write some documentation

### Dependencies
- [AI Model Hub] (`tools.doji.model-hub`)
- [tools.doji.transformers]
- [tools.doji.pngcs]

[OpenUPM]: https://openupm.com/packages/tools.doji.diffusers
[Documentation (coming soon)]: https://github.com/julienkay/tools.doji.diffusers
[Feedback/Questions]: https://discussions.unity.com/t/stable-diffusion-diffusers-transformers-package/332701?u=julienkay
[diffusers]: https://github.com/huggingface/diffusers
[tools.doji.transformers]: https://github.com/julienkay/tools.doji.transformers
[tools.doji.pngcs]: https://github.com/julienkay/tools.doji.pngcs
[AI Model Hub]: https://docs.doji-tech.com/tools.doji.model-hub
[julienkay/sd-turbo]: https://huggingface.co/julienkay/sd-turbo
