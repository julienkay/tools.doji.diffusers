# SDXL

[SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) by Stability AI makes 1024 × 1024 images with much more detail than Stable Diffusion 1.5. Most SDXL models people use today are fine-tunes, published as one checkpoint file. This page uses [Juggernaut XI](https://huggingface.co/RunDiffusion/Juggernaut-XI-v11) by RunDiffusion.

![Five images by Juggernaut XI: a fisherman in a yellow raincoat, an aerial autumn valley, a red-haired woman in a park, a glowing fantasy tree city, a Scandinavian living room](../images/models/sdxl-juggernaut.webp)

```csharp
using var pipe = await StableDiffusionXLPipeline.FromSingleFileAsync(
    "RunDiffusion/Juggernaut-XI-v11", "Juggernaut-XI-byRunDiffusion.safetensors",
    config: "RunDiffusion/Juggernaut-XI-v11");
pipe.EnableModelCpuOffload();
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = "Cinematic portrait photograph of an old fisherman with a weathered face and a short grey beard, " +
        "wearing a bright yellow raincoat, rain drops on his skin, a foggy harbor behind him, soft golden side light, " +
        "shot on an 85mm lens, shallow depth of field",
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

- Full sentences work for scenes and instructions. Comma-separated tags work too: the woman above came from "photograph, young woman, freckles, curly red hair, cream knitted sweater, autumn park, falling leaves, golden hour backlight, warm bokeh, gentle smile, vintage Leica, 50mm, film grain".
- Name the kind of picture and the light: "food photography", "aerial landscape photograph", "concept art", "soft morning window light". Photos look most real at a guidance of 4 to 5, painted styles at about 6.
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
