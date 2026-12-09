# FLUX.3 [klein]

[FLUX.3 [klein]](https://huggingface.co/black-forest-labs/flux-3-image-klein) by Black Forest Labs makes detailed 1024 × 1024 images from long captions. It gives the best images of this package, and it is also the slowest.

![Five images generated with FLUX.3 klein](../images/flux3-klein-gallery.webp)

```csharp
using var pipe = await Flux3KleinPipeline.FromSingleFileAsync("AtomicChat/FLUX-3-Image-Klein-GGUF",
    "FLUX-3-Image-Klein-Q8_0.gguf", "text_encoders/Qwen3-VL-4B-Instruct-Q8_0.gguf", "vae/ae.safetensors");
pipe.EnableModelCpuOffload();
using var output = await pipe.GenerateAsync(new Text2ImageParameters {
    Prompt = caption,
});
```

The defaults of the pipeline are the right settings for this model.

## Settings

| Setting | Use |
|---|---|
| Size | 1024 × 1024 (the default). Smaller sizes are faster. |
| `NumInferenceSteps` | 16 (the default). The model was distilled for 16 steps. |
| `GuidanceScale` | No effect. The model was distilled without guidance. |
| `NegativePrompt` | Not supported. |

## Tips

- **Write a full caption, not a short prompt.** The model learned from captions that describe the whole scene: the subject, the setting, the light, the colors and the style, in several sentences. A short prompt gives a plain, generic image. A language model can turn a short idea into such a caption.
- `EnableModelCpuOffload()` halves the GPU memory, and `EnableFlashAttention()` lowers it further at large sizes.
- Q8_0 is close to the original weights. The smaller quantized files need less memory and change the image a little.
