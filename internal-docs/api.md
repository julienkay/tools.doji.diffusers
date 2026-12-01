# Public API

How a user calls the package, and why it looks like this. Decided 2026-11-30, before the OpenUPM release of 0.4.0.

## One layer

The pipelines are the API. There is no separate high-level class.

Version 0.3 had `StableDiffusion`, a wrapper that took strings and textures and returned a `RenderTexture`. It covered only Stable Diffusion models with an img2img variant, held a fixed 512×512 texture, and repeated each option of the pipelines. Every new pipeline or option meant a second API to keep in step.

Unity types now sit at the edges of the one API:

- Images go in as `PipelineImageInput`, which a `Texture` or a `Tensor<float>` converts to implicitly. This is diffusers' `PipelineImageInput`, which takes PIL images, NumPy arrays or tensors.
- Results come out as an output object (`ImagePipelineOutput`, `MarigoldDepthOutput`) that converts to a `Texture2D` or a PNG file.
- Prompts are `PromptInput`, a struct that a `string`, a `List<string>` or a `string[]` converts to implicitly, like diffusers' `str` or `List[str]`. The tokenizer type `Input` of `tools.doji.transformers` stays internal, so a project needs no reference to that assembly. A single prompt allocates nothing. A batch keeps a reference to the list instead of a copy, so a program can fill one list again for each run without garbage. The metadata takes a copy. Callbacks are C# delegates.

## Batches

A batch of prompts gives `NumImagesPerPrompt` images per prompt, in diffusers' order: the images of prompt 0, then those of prompt 1. `Latents` has one item per image. The Stable Diffusion pipelines run the whole batch in each model run. The FLUX pipelines run one image after the other, so a batch needs no more GPU memory than one image. They draw the noise of all images from one seed, as diffusers does, and call `Callback` for each step of each image.

## Calls

```csharp
using var pipe = await AutoPipelineForText2Image.FromPretrainedAsync("julienkay/sd-turbo");
using var output = await pipe.GenerateAsync(new() { Prompt = "a red fox in the snow", Seed = 42 });
output.SaveAsPng("fox.png");
Texture2D texture = output.ToTexture();
```

```csharp
using var pipe = await StableDiffusionXLPipeline.FromPretrainedAsync("stabilityai/stable-diffusion-xl-base-1.0");
using var output = await pipe.GenerateAsync(new StableDiffusionXLParameters {
    Prompt = "a red fox in the snow",
    OriginalSize = (2048, 2048),
});
```

```csharp
using var img2img = AutoPipelineForImage2Image.FromPipe(pipe);   // shares the models of pipe
using var output = img2img.Generate(new() { Prompt = "a fox, watercolor", Image = texture, Strength = 0.6f });
```

## Parameters

One parameters class per set of diffusers `__call__` arguments, in a hierarchy where the signatures of diffusers nest:

| Class | Adds | Pipelines |
|---|---|---|
| `PipelineParameters` (abstract) | `NumInferenceSteps`, `Seed`, `Latents`, `Callback` | all |
| `Text2ImageParameters` | `Prompt`, `NegativePrompt`, `Width`, `Height`, `GuidanceScale`, `NumImagesPerPrompt`, `Eta`, `GuidanceRescale` | `StableDiffusionPipeline`, `Flux2KleinPipeline`, `Flux3KleinPipeline` |
| `Image2ImageParameters` | `Image`, `Strength` | `StableDiffusionImg2ImgPipeline` |
| `StableDiffusionXLParameters` | `OriginalSize`, `CropsCoordsTopLeft`, `TargetSize` | `StableDiffusionXLPipeline` |
| `StableDiffusionXLImg2ImgParameters` | the SDXL sizes, `AestheticScore`, `NegativeAestheticScore` | `StableDiffusionXLImg2ImgPipeline` |
| `StableDiffusionXLControlNetParameters` | `Image`, `ControlnetConditioningScale`, `GuessMode`, `ControlGuidanceStart`, `ControlGuidanceEnd` | `StableDiffusionXLControlNetPipeline` |
| `MarigoldDepthParameters` | `Image`, `EnsembleSize`, `ProcessingResolution`, ... | `MarigoldDepthPipeline` |

Rules:

- A pipeline takes its own class or a base class. `StableDiffusionXLPipeline` takes `Text2ImageParameters`, so `AutoPipelineForText2Image` works for every text-to-image model. A class with options that the pipeline does not have is an `ArgumentException`, not silently ignored.
- An option that does not apply to a pipeline is an `ArgumentException`, for example `Width` for img2img (the image sets the size) or `NegativePrompt` for a distilled FLUX model.
- Null means the default of the pipeline. `GetDefaultParameters()` shows the defaults.
- The pipeline works on a copy. The caller's object is never changed, so one object can run many times.
- JSON names are diffusers' argument names (`num_inference_steps`). `Latents`, `Callback` and `Image` are not serialized.

## Outputs

`Generate` returns an output object that owns its tensors, like diffusers' `ImagePipelineOutput`. The caller disposes it. Before, `Generate` returned a tensor that the next call freed.

- `ImagePipelineOutput`: `Images` (batch, 3, height, width) in [0, 1], `Metadata`, `ToTexture(index)`, `EncodeToPng(index)`, `SaveAsPng(path, index)`.
- `MarigoldDepthOutput`: `Prediction`, `Uncertainty` (or null), `Metadata`.

`Metadata` describes the run that made the output: model, pipeline, scheduler, package version, and the parameters with the defaults filled in, the seed included. `GetMetadata()` of 0.3 described "the last run", and is gone.

## PNG files

`SaveAsPng` encodes once with `ImageConversion.EncodeArrayToPNG`, from the tensor, without a texture, and puts the metadata JSON in an `iTXt` chunk with the keyword `parameters` before the file is written. `PngMetadata.Read` reads it back, also from `tEXt` chunks of older files. This replaces `PNGUtils`, which wrote the file and then rewrote it with PngCS, and removes the dependency on `tools.doji.pngcs`.

## Loading

- `XxxPipeline.FromPretrained(Async)` loads one pipeline type, as before.
- `AutoPipelineForText2Image` and `AutoPipelineForImage2Image` pick the pipeline from `model_index.json`, like diffusers. `FromPipe` makes one from the models of another pipeline (diffusers' `from_pipe`). They replace `DiffusionPipeline.FromPretrainedImg2Img` and `As<T>()`.
- `DiffusionPipeline.FromPretrained(Async)` returns the pipeline of `model_index.json` as `DiffusionPipeline`, like diffusers.

## Memory options

`IDiffusionPipeline` has the memory options, so a pipeline from an auto pipeline has them too: `EnableModelCpuOffload`, `EnableSequentialCpuOffload`, `EnableAttentionSlicing`, `EnableFlashAttention`, and `EnableVaeTiling` (diffusers' `enable_vae_tiling`).

## Color space

Texture inputs are read as sRGB bytes, whatever the project's color space: the pipeline blits the texture to an sRGB render texture and reads its pixels. `ToTexture` returns an sRGB `RGBA32` texture with the bytes of the image. Both give the same pixel values as diffusers in linear and in gamma projects.
