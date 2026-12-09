# SD Turbo

[SD Turbo](https://huggingface.co/stabilityai/sd-turbo) by Stability AI makes an image in one step. It is the fastest model of this package, and a good first test that everything works.

![Three images by SD Turbo: a red fox in snow, a reading nook, a lighthouse](../images/models/sd-turbo.webp)

```csharp
using var pipe = await AutoPipelineForText2Image.FromPretrainedAsync("julienkay/sd-turbo");
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = "A photo of a red fox sitting in a snowy forest, golden hour",
    NumInferenceSteps = 1,
    GuidanceScale = 0f,
});
```

## Settings

| Setting | Use |
|---|---|
| Size | 512 × 512 |
| `NumInferenceSteps` | 1. Up to 4 can add detail. |
| `GuidanceScale` | 0. The model was trained without guidance. |
| `NegativePrompt` | No effect. |

## Tips

- Write one short sentence that describes the image.
- Quality is lower than the larger models: faces, hands and text often fail.
- For image to image, `NumInferenceSteps` × `Strength` must be at least 1, for example 2 steps at a strength of 0.5.
