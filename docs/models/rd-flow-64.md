# RD Flow 64

[RD Flow 64](https://huggingface.co/Retro-Diffusion/rd-flow-64) by Retro Diffusion draws 64 × 64 pixel art. Each pixel is a color of a palette, or transparent, so the images are clean sprites and scenes, ready for a game.

![Six transparent sprites (a knight, a treasure chest, a phoenix, an isometric cottage, a slime, a spellbook) and six scenes (a tavern, a shrine, a neon street, a castle, a sunken ship, a village under the northern lights)](../images/rd-flow-64.webp)

```csharp
using var pipe = await RDFlowPipeline.FromPretrainedAsync();
var output = await pipe.GenerateAsync(new RDFlowParameters {
    Prompt = caption,
    NumImages = 4,
});
Texture2D sprite = output.Images[0].ToTexture();
```

RD Flow 64 is not a diffusers model, so `RDFlowPipeline` has its own parameters and output, and `AutoPipelineForText2Image` does not load it.

## Settings

| Setting | Use |
|---|---|
| Size | 64 × 64 only. |
| `NumInferenceSteps` | 16 (the default). |
| `GuidanceScale` | 3 to 4 (default 4). |
| `Transparent` | True (the default) for a sprite on a transparent background. False for a full scene. |
| `Palette` | Optional. Locks the colors: the model draws with these colors only. |

![The same castle caption with a free palette, and with the PICO-8 palette locked](../images/rd-flow-64-palette.webp)

The same caption with the palette the model picks (left) and with the 16 colors of PICO-8 locked (right).

## Tips

- **Write a long caption: 120 to 200 words** of plain sentences. The model learned from such captions, and short prompts give much worse images. The [prompting guide](https://github.com/Retro-Diffusion/rd-flow-64/blob/main/PROMPTING.md) of Retro Diffusion shows the order to describe things in.
- Don't write "pixel art", "sprite", "64x64" or "image": the model knows already.
- There is no negative prompt, and anything you name can show up in the image.
- Transparent sprites come out better than full scenes.
- `ToTexture` uses point filtering, so the pixels stay sharp when you scale the texture. Without `Palette`, `RDFlowImage.Palette` returns the colors the model picked.
- The prompt reader is the same file as the text encoder of FLUX.3 [klein]. If you use both, it downloads once.
