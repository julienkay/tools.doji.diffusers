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

## Example caption

The knight of the gallery above, from seed 2. The caption follows the order of the prompting guide: what it is, the parts from top to bottom, the pose, the view and framing, the background, and the rendering.

> A young knight hero in polished steel armour stands ready for adventure. The helmet is rounded steel with a narrow dark visor slit and a short crimson plume rising from the top and curling backward. A deep blue cape hangs from both shoulders down to the back of the knees, its inner lining a darker navy. The breastplate is bright silver with a pale blue-white highlight across the chest and a small gold emblem of a sun at its centre. Silver pauldrons cover both shoulders, and brown leather gloves grip a straight steel sword held upright in the right hand, its blade pale grey with a gold crossguard. The left arm carries a round wooden shield with a blue face and a silver rim. Steel greaves cover the legs, ending in dark brown boots. The knight stands upright in a confident pose, feet apart, facing the viewer at a slight angle. It is shown in three-quarter view, full body, centred in the frame and filling most of its height. The whole knight is visible with a clear margin on every side and nothing cut off. The background is transparent. The art uses a dark outline, soft shading with light from the upper left, and a palette of silver, deep blue, crimson, gold and brown.
