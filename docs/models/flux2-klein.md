# FLUX.2 [klein]

[FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) by Black Forest Labs makes 1024 × 1024 images in four steps. It follows prompts much better than the Stable Diffusion models, and it can write short text in images.

![Three images by FLUX.2 klein: a red fox in snow, a reading nook, a lighthouse](../images/models/flux2-klein.webp)

```csharp
using var pipe = await Flux2KleinPipeline.FromPretrainedAsync("julienkay/FLUX.2-klein-4B-sentis-uint8");
pipe.EnableModelCpuOffload();
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = "A photo of a red fox sitting in a snowy forest, golden hour",
});
```

The defaults of the pipeline are the right settings for this model.

## Settings

| Setting | Use |
|---|---|
| Size | 1024 × 1024 (the default). |
| `NumInferenceSteps` | 4 (the default). The model was distilled for 4 steps. |
| `GuidanceScale` | No effect. The model was distilled without guidance. |
| `NegativePrompt` | Not supported. |

## Tips

- Write full sentences. The way you write the prompt changes the result much more than with Stable Diffusion.
- Put text that the image must show in quotes, for example: a cat holding a sign that says "hello world".
- `EnableModelCpuOffload()` keeps only the active model on the GPU and lowers the memory a lot.
- The model also comes as GGUF files, for example [unsloth/FLUX.2-klein-4B-GGUF](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF). See [Loading Models](../manual/loading-models.md).
