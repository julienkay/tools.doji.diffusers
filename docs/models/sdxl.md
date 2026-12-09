# SDXL

[SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) by Stability AI makes 1024 × 1024 images with much more detail than Stable Diffusion 1.5. Most SDXL models people use today are fine-tunes, published as one checkpoint file. This page uses [Juggernaut XI](https://huggingface.co/RunDiffusion/Juggernaut-XI-v11) by RunDiffusion.

![Three portrait images by Juggernaut XI: a red fox in snow, a reading nook, a lighthouse](../images/models/sdxl-juggernaut.webp)

```csharp
using var pipe = await StableDiffusionXLPipeline.FromSingleFileAsync(
    "RunDiffusion/Juggernaut-XI-v11", "Juggernaut-XI-byRunDiffusion.safetensors",
    config: "RunDiffusion/Juggernaut-XI-v11");
pipe.EnableModelCpuOffload();
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = "A photo of a red fox sitting in a snowy forest, golden hour, highly detailed",
    Width = 832,
    Height = 1216,
    NumInferenceSteps = 35,
    GuidanceScale = 5f,
});
```

## Settings

| Setting | Use |
|---|---|
| Size | About one megapixel: 1024 × 1024, 832 × 1216 (portrait) or 1216 × 832 (landscape). Smaller images look worse. |
| `NumInferenceSteps` | 30 to 40. |
| `GuidanceScale` | 3 to 7. Lower looks more realistic. |
| `NegativePrompt` | Optional. |

## Tips

- Full sentences work for scenes and instructions. Comma-separated tags work for quick tests.
- SDXL needs more GPU memory than many GPUs have. Call `EnableModelCpuOffload()`, and `EnableVaeTiling()` if the decode at the end runs out of memory.
- The base model [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) loads with `FromPretrainedAsync`. See [Loading Models](../manual/loading-models.md).

## ControlNet

A ControlNet keeps the structure of an image, here its edges, and lets the prompt change everything else.

![A canny edge map of a village, restyled by SDXL with ControlNet as a watercolor and as a winter scene](../images/sdxl-controlnet-canny.webp)

```csharp
var controlnet = await ControlNetModel.FromPretrainedAsync("diffusers/controlnet-canny-sdxl-1.0");
using var pipe = await StableDiffusionXLControlNetPipeline.FromSingleFileAsync(
    "RunDiffusion/Juggernaut-XI-v11", "Juggernaut-XI-byRunDiffusion.safetensors", controlnet,
    config: "RunDiffusion/Juggernaut-XI-v11");
using var output = await pipe.GenerateAsync(new StableDiffusionXLControlNetParameters {
    Prompt = "a village in winter, watercolor",
    Image = cannyEdges,
    ControlnetConditioningScale = 0.5f,
});
```

- `Image` is an edge map: white edges on black, for example from a Canny edge filter.
- `ControlnetConditioningScale` 0.5 is the value the ControlNet authors recommend. Higher follows the edges more closely.
