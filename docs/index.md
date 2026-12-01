# Diffusers

Run diffusion models for image generation with Unity Inference Engine: Stable Diffusion 1.5, 2.1 and XL, SDXL fine-tunes, FLUX.2 [klein] and FLUX.3 [klein]. The pipelines, models and schedulers follow Hugging Face [diffusers](https://huggingface.co/docs/diffusers).

```csharp
using Doji.AI.Diffusers;

var pipe = await StableDiffusionXLPipeline.FromSingleFileAsync(
    "RunDiffusion/Juggernaut-XI-v11", "Juggernaut-XI-byRunDiffusion.safetensors",
    config: "RunDiffusion/Juggernaut-XI-v11");
using var output = await pipe.GenerateAsync(new StableDiffusionXLParameters { Prompt = "A photo of a red fox in a snowy forest" });
output.SaveAsPng("fox.png");
```

## Manual

- [Loading Models](manual/loading-models.md)

## API Reference

- [Scripting API](api/index.md)
