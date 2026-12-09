# Generating Images

A pipeline takes a parameters object and returns an output object. The classes follow diffusers: `AutoPipelineForText2Image`, `StableDiffusionXLPipeline`, `num_inference_steps` as `NumInferenceSteps`, and so on.

## Text to image

```csharp
using Doji.AI.Diffusers;
using UnityEngine;

using var pipe = await AutoPipelineForText2Image.FromPretrainedAsync("julienkay/sd-turbo");
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = "A photo of a red fox in a snowy forest",
    NumInferenceSteps = 1,
    GuidanceScale = 0f,
    Seed = 42,
});
Texture2D texture = output.ToTexture();
output.SaveAsPng("fox.png");
```

`AutoPipelineForText2Image` reads the `model_index.json` of the model and creates its pipeline, as in diffusers. It works for every text-to-image model of this package. To load one pipeline type, call it directly, for example `StableDiffusionXLPipeline.FromPretrainedAsync`. See [Loading Models](loading-models.md).

`GenerateAsync` runs over several frames, so the application keeps rendering while the models run. `Generate` runs on the main thread and returns when it is done.

## Parameters

A property you don't set is the default of the pipeline. `GetDefaultParameters()` of a pipeline class, for example `StableDiffusionXLPipeline`, shows the defaults. The pipeline works on a copy, so you can run the same object again, for example with another `Seed`.

| Class | Adds | For |
|---|---|---|
| `Text2ImageParameters` | `Prompt`, `NegativePrompt`, `Width`, `Height`, `GuidanceScale`, `NumImagesPerPrompt`, `Eta`, `GuidanceRescale` | every text-to-image pipeline |
| `StableDiffusionXLParameters` | `OriginalSize`, `CropsCoordsTopLeft`, `TargetSize` | `StableDiffusionXLPipeline` |
| `Image2ImageParameters` | `Image`, `Strength` | `StableDiffusionImg2ImgPipeline` |
| `StableDiffusionXLImg2ImgParameters` | the SDXL sizes, `AestheticScore`, `NegativeAestheticScore` | `StableDiffusionXLImg2ImgPipeline` |
| `StableDiffusionXLControlNetParameters` | `Image`, `ControlnetConditioningScale`, `GuessMode`, `ControlGuidanceStart`, `ControlGuidanceEnd` | `StableDiffusionXLControlNetPipeline` |
| `MarigoldDepthParameters` | `Image`, `EnsembleSize`, `ProcessingResolution`, `OutputUncertainty`, ... | `MarigoldDepthPipeline` |

All of them have `NumInferenceSteps`, `Seed`, `Latents` and `Callback`. A pipeline takes its own class or a base class of it. An option that the pipeline doesn't have throws an `ArgumentException`, for example `Width` for image to image, where the image sets the size.

## Batches

`Prompt` takes a `string`, a `string[]` or a `List<string>`. Each prompt gives `NumImagesPerPrompt` images, in the order of the prompts:

```csharp
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = new[] { "a red fox", "a snowy owl" },
    NumImagesPerPrompt = 2,
});
for (int i = 0; i < output.Count; i++) {
    output.SaveAsPng($"image-{i}.png", i);   // fox, fox, owl, owl
}
```

`NegativePrompt` takes one prompt for all images, or one per prompt. The Stable Diffusion pipelines run the whole batch at once. The FLUX pipelines run one image after the other, so a batch needs no more GPU memory than one image.

## Outputs

The output owns its tensors: dispose it when you're done, for example with `using`.

- `ToTexture(index)` returns a new `Texture2D`. You destroy it.
- `SaveAsPng(path, index)` and `EncodeToPng(index)` write a PNG file.
- `Images` is the tensor of all images, (batch, 3, height, width) in [0, 1].
- `Metadata` describes the run: the model, the pipeline, the scheduler and all parameters, the seed included. PNG files hold it, and `PngMetadata.Read(path)` reads it back.

## Image to image

```csharp
using var img2img = AutoPipelineForImage2Image.FromPipe(pipe);   // shares the models of pipe
using var output = await img2img.GenerateAsync(new Image2ImageParameters {
    Prompt = "a red fox in a snowy forest, watercolor",
    Image = texture,
    Strength = 0.6f,
});
```

`Image` takes a `Texture` or a `Tensor<float>`. `Strength` sets how much the image changes, from 0 to 1. `FromPipe` loads only the VAE encoder. Dispose the new pipeline before the pipeline that owns the models. `AutoPipelineForImage2Image.FromPretrainedAsync` loads an image-to-image pipeline on its own.

## ControlNet

A ControlNet keeps the structure of a conditioning image, for example its edges, and lets the prompt change everything else:

```csharp
var controlnet = await ControlNetModel.FromPretrainedAsync("diffusers/controlnet-canny-sdxl-1.0");
using var pipe = await StableDiffusionXLControlNetPipeline.FromPretrainedAsync(
    "stabilityai/stable-diffusion-xl-base-1.0", controlnet);
using var output = await pipe.GenerateAsync(new StableDiffusionXLControlNetParameters {
    Prompt = "a village in winter",
    Image = cannyEdges,
    ControlnetConditioningScale = 0.5f,
});
```

The pipeline disposes the ControlNet. `FromSingleFileAsync` takes a checkpoint file and a ControlNet in the same way.

## Depth with Marigold

```csharp
using var pipe = await MarigoldDepthPipeline.FromPretrainedAsync("prs-eth/marigold-depth-v1-1");
using var output = await pipe.GenerateAsync(new MarigoldDepthParameters {
    Image = texture,
    EnsembleSize = 5,
    OutputUncertainty = true,
});
Texture2D depth = output.ToTexture();
```

`Prediction` holds the depth in [0, 1], and `Uncertainty` the disagreement of the ensemble. `ToTexture` and `SaveAsPng` give the depth in gray.

## Pixel art with RD Flow 64

[RD Flow 64](https://huggingface.co/Retro-Diffusion/rd-flow-64) by Retro Diffusion draws 64×64 pixel art. Each pixel is a color of a palette, or transparent. It is not a diffusers model, so `RDFlowPipeline` has its own parameters and output, and `AutoPipelineForText2Image` does not load it.

```csharp
using var pipe = await RDFlowPipeline.FromPretrainedAsync();
var output = await pipe.GenerateAsync(new RDFlowParameters {
    Prompt = caption,
    NumImages = 4,
    Seed = 1,
});
Texture2D sprite = output.Images[0].ToTexture();
```

- Write a long caption: the model learned from captions of 120 to 200 words, and short prompts give much worse images. The [prompting guide](https://github.com/Retro-Diffusion/rd-flow-64/blob/main/PROMPTING.md) of RD Flow shows the form.
- `Transparent` (default true) gives a transparent background. Set it to false for a full scene.
- `Palette` locks the colors: the model draws with these colors only. Without it, the model picks its palette, and `RDFlowImage.Palette` returns it.
- `ToTexture` uses point filtering, so the pixels stay sharp when you scale the texture.
- The prompt reader is the Qwen3-VL-4B text encoder in the GGUF repository of FLUX.3 [klein]. If you use FLUX.3 too, the file is downloaded once.

## Progress

`Callback` runs after each denoising step:

```csharp
var parameters = new Text2ImageParameters {
    Prompt = "a red fox",
    Callback = (step, timestep, latents) => Debug.Log($"Step {step + 1}"),
};
```

`latents` belongs to the pipeline and is valid only during the call. The FLUX pipelines call it for each step of each image.

## GPU memory

Each pipeline has the memory options of diffusers. Call them after loading:

| Call | Effect |
|---|---|
| `EnableModelCpuOffload()` | Keeps only the model that runs on the GPU. |
| `EnableSequentialCpuOffload()` | Keeps only the layers that run on the GPU. Slowest, lowest memory. |
| `EnableAttentionSlicing()` | Computes attention in slices. |
| `EnableFlashAttention()` | Computes attention in tiles on the GPU, so the scores are never in memory. |
| `EnableVaeTiling()` | Decodes large images in tiles. |

SDXL at 1024×1024 and FLUX need more memory than many GPUs have. Start with `EnableModelCpuOffload()`.
