# tools.doji.diffusers

Diffusion models for Unity Inference Engine, ported from Hugging Face diffusers: Stable Diffusion, SDXL, FLUX, image to image, ControlNet and Marigold depth.

```csharp
using var pipe = await AutoPipelineForText2Image.FromPretrainedAsync("julienkay/sd-turbo");
using var output = await pipe.GenerateAsync(new Text2ImageParameters { Prompt = "a red fox", NumInferenceSteps = 1, GuidanceScale = 0f });
output.SaveAsPng("fox.png");
```

Documentation: https://docs.doji-tech.com/tools.doji.diffusers/
