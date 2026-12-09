# Diffusers

Run diffusion models on-device with Unity Inference Engine: Stable Diffusion 1.5, 2.1 and XL, SDXL fine-tunes, FLUX.2 [klein] and FLUX.3 [klein], image to image, ControlNet, and Marigold depth. The pipelines, models and schedulers follow Hugging Face [diffusers](https://huggingface.co/docs/diffusers).

```csharp
using Doji.AI.Diffusers;

using var pipe = await AutoPipelineForText2Image.FromPretrainedAsync("julienkay/sd-turbo");
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = "A photo of a red fox in a snowy forest",
    NumInferenceSteps = 1,
    GuidanceScale = 0f,
});
output.SaveAsPng("fox.png");
```

## Manual

- [Generating Images](manual/generating-images.md)
- [Loading Models](manual/loading-models.md)

## Models

Example images, loading code and the best settings for each tested model: [Models](models/index.md).

## API Reference

- [Scripting API](api/index.md)
