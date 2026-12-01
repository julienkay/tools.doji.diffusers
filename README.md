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

- The package declares no model. Write the loading code. In the Editor, a load of a model that the project does not have yet opens the AI Model Hub load prompt. The prompt shows the files that the load reads and their size. **Add** writes them to the project manifest and downloads them. An async load waits and continues. A sync load (`FromPretrained`, `FromSingleFile`) fails at once: run it again after the download.
- For a pipeline repository, the prompt takes only the files that the pipeline reads: `model_index.json`, the configs and tokenizer files, and one model file per part. It leaves out PyTorch weights, `safety_checker`, parts that you pass in, and `vae_encoder` for txt2img. To add a model without code, use `Project Settings > Doji > AI > AI Model Hub`.
- The prompt writes the commit of `main` as `revision`. Keep it for reproducible builds.
- Each part of a pipeline, for example `unet`, is `{part}/model.sentis` or `{part}/model.onnx`. Prefer repositories with `.sentis` files, such as [julienkay/FLUX.2-klein-4B-sentis-uint8]: they load as they are. AI Model Hub converts `.onnx` files once, which takes time and memory. When the project has both files of a part, the pipeline loads the `.sentis` file.
- FLUX.2 [klein] also loads its transformer and text encoder from GGUF files, for example the Q8_0 files of `unsloth/FLUX.2-klein-4B-GGUF` and `unsloth/Qwen3-4B-GGUF`. Pass the parts to the pipeline. The pipeline repository then downloads only `model_index.json`, the scheduler, the tokenizer and the VAE:

  ```csharp
  var transformer = Flux2Transformer.FromSingleFile("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q8_0.gguf");
  var textEncoder = TextEncoder.FromSingleFile("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q8_0.gguf");
  var pipe = Flux2KleinPipeline.FromPretrained("julienkay/FLUX.2-klein-4B-sentis-uint8", transformer: transformer, textEncoder: textEncoder);
  ```
- FLUX.3 [klein] loads from one repository with GGUF and `.safetensors` files, for example `AtomicChat/FLUX-3-Image-Klein-GGUF`. Only the three files download, not the other quantizations:
  ```csharp
  var pipe = Flux3KleinPipeline.FromSingleFile("AtomicChat/FLUX-3-Image-Klein-GGUF",
      "FLUX-3-Image-Klein-Q8_0.gguf", "text_encoders/Qwen3-VL-4B-Instruct-Q8_0.gguf", "vae/ae.safetensors");
  ```
- SDXL loads from one checkpoint file with the tensor names of Stability AI, such as most SDXL fine-tunes, as `from_single_file` does in diffusers. The configs and tokenizers come from the diffusers repository `config`, by default `stabilityai/stable-diffusion-xl-base-1.0`. Only its json and txt files download:
  ```csharp
  var pipe = StableDiffusionXLPipeline.FromSingleFile("RunDiffusion/Juggernaut-XI-v11",
      "Juggernaut-XI-byRunDiffusion.safetensors", config: "RunDiffusion/Juggernaut-XI-v11");
  ```
- A part without a `.sentis` or `.onnx` file loads from the `.safetensors` weights of diffusers' own format, for example `unet/diffusion_pytorch_model.fp16.safetensors`. The pipeline builds the model in C#; nothing is converted. This works for the Stable Diffusion, SDXL, ControlNet and Marigold parts.
- SDXL with ControlNet takes a `ControlNetModel` in diffusers' own format and the SDXL weights in diffusers' own format or as one Stability AI checkpoint. The conditioning image is a texture, or a tensor in [0, 1] of shape (1, 3, height, width):
  ```csharp
  var controlnet = ControlNetModel.FromPretrained("diffusers/controlnet-canny-sdxl-1.0");
  var pipe = StableDiffusionXLControlNetPipeline.FromPretrained("stabilityai/stable-diffusion-xl-base-1.0", controlnet);
  using var output = pipe.Generate(new StableDiffusionXLControlNetParameters { Prompt = "a cat", Image = cannyEdges, ControlnetConditioningScale = 0.5f });
  ```
- Marigold estimates depth from a texture or a tensor in [0, 1] of shape (1, 3, height, width), for example with `prs-eth/marigold-depth-v1-1`. `Prediction` of the output is a depth map in [0, 1] of shape (1, 1, height, width):
  ```csharp
  var marigold = MarigoldDepthPipeline.FromPretrained("prs-eth/marigold-depth-v1-1");
  using var depth = marigold.Generate(new MarigoldDepthParameters { Image = image, EnsembleSize = 5 });
  ```
- A path of a folder on this device loads from that folder, as `from_pretrained(path)` does in diffusers, without a manifest. AI Model Hub does not convert ONNX files of a folder, so the folder needs `.sentis` files.
- Builds bundle the models, or download them at runtime, as the AI Model Hub project settings say. Batch mode and players do not show the prompt: a missing model fails with the manifest entry to add.

Review each model's license on Hugging Face before you use it.

### Usage

```csharp
using Doji.AI.Diffusers;

// Works on every platform. Models set to download at runtime are fetched on first use.
var pipe = await AutoPipelineForText2Image.FromPretrainedAsync("julienkay/sd-turbo", progress: progress);
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = "a cat", NumInferenceSteps = 1, GuidanceScale = 0f,
});
Texture2D texture = output.ToTexture();  // you destroy it
output.SaveAsPng("cat.png");             // with the parameters of the run in the file

// img2img with the models of the same pipeline
using var img2img = AutoPipelineForImage2Image.FromPipe(pipe);
using var variation = await img2img.GenerateAsync(new Image2ImageParameters {
    Prompt = "a cat, watercolor", Image = texture, Strength = 0.6f,
});
```

Each pipeline family has its own parameters class, for example `StableDiffusionXLParameters` for the micro-conditioning of SDXL. Null means the default of the pipeline: `GetDefaultParameters()` shows them. The output owns its tensors: dispose it when done. `Metadata` of the output holds the seed and the defaults the run used. `PngMetadata.Read` reads them back from a PNG file.

`FromPretrained` (without `Async`) loads without waiting. It works in the Editor and for bundled or already downloaded models on Windows, macOS, Linux and iOS.

### Performance

FLUX.3 [klein] from the Q8_0 files of `AtomicChat/FLUX-3-Image-Klein-GGUF`, 16 steps, one image after the load. GPU memory is the nvidia-smi peak above idle. Measured 2026-11-30 on an RTX 3060 12 GB, Unity 6000.3.8f1, Direct3D 11, Inference Engine 2.6.1.

| Size | Memory switches | Time per image | Peak GPU memory |
|---|---|---|---|
| 512×512 | `EnableFlashAttention` | 36–48 s | 11.0 GB |
| 512×512 | `EnableModelCpuOffload`, `EnableFlashAttention` | 47 s | 5.5 GB |
| 768×768 | `EnableModelCpuOffload`, `EnableFlashAttention` | 95 s | 5.8 GB |
| 1024×1024 | `EnableModelCpuOffload`, `EnableFlashAttention` | 172 s | 7.3–8.3 GB |

### Features/Roadmap
Some things that might be worked on next are:
- [x] add/fix classifier-free guidance
- [ ] support more models
  - [x] SD 1.5
  - [x] SD 2.1
  - [x] SDXL
  - [x] SD-Turbo
  - [x] SDXL-Turbo
  - [x] FLUX.2 [klein] (txt2img)
  - [x] FLUX.3 [klein] (txt2img, step-distilled)
  - [ ] LoRA models
- [ ] more scheduler implementations
  - [x] PNDM
  - [x] DDIM
  - [x] EulerDiscrete
  - [x] EulerAncestralDiscrete
  - [x] FlowMatchEulerDiscrete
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
  - [x] marigold depth
  - [x] ControlNet (SDXL)
- [x] async pipeline methods (sliced inference)
- [ ] support multiple images per prompt
- [ ] write some documentation

### Dependencies
- [AI Model Hub] (`tools.doji.model-hub`)
- [tools.doji.transformers]

[OpenUPM]: https://openupm.com/packages/tools.doji.diffusers
[Documentation (coming soon)]: https://github.com/julienkay/tools.doji.diffusers
[Feedback/Questions]: https://discussions.unity.com/t/stable-diffusion-diffusers-transformers-package/332701?u=julienkay
[diffusers]: https://github.com/huggingface/diffusers
[tools.doji.transformers]: https://github.com/julienkay/tools.doji.transformers
[AI Model Hub]: https://docs.doji-tech.com/tools.doji.model-hub
[julienkay/sd-turbo]: https://huggingface.co/julienkay/sd-turbo
[julienkay/FLUX.2-klein-4B-sentis-uint8]: https://huggingface.co/julienkay/FLUX.2-klein-4B-sentis-uint8
