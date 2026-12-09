# Stable Diffusion 1.5

[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) is the classic 512 × 512 model. It is small and fast, and many fine-tunes are based on it.

![Three images by Stable Diffusion 1.5: a red fox in snow, a reading nook, a lighthouse](../images/models/stable-diffusion-1-5.webp)

```csharp
using var pipe = await AutoPipelineForText2Image.FromPretrainedAsync("julienkay/stable-diffusion-v1-5");
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = "A photo of a red fox sitting in a snowy forest, golden hour, highly detailed",
    NegativePrompt = "blurry, low quality",
});
```

## Settings

| Setting | Use |
|---|---|
| Size | 512 × 512, the size it was trained on. Larger images often repeat the subject. |
| `NumInferenceSteps` | 25 to 50 (default 50). |
| `GuidanceScale` | About 7.5 (the default). |
| `NegativePrompt` | Names what you don't want, for example "blurry, low quality". |

## Tips

- Short phrases separated by commas work well: subject, setting, light, style.
- The model is weak at text in images, at faces in the distance, and at exact layouts ("a red cube on a blue sphere").
- It understands English prompts best.
