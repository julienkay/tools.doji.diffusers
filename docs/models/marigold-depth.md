# Marigold Depth

[Marigold Depth](https://huggingface.co/prs-eth/marigold-depth-v1-1) by PRS-ETH estimates the depth of an image: how far each pixel is from the camera. It is built on Stable Diffusion, so it handles many kinds of images, photos and paintings alike.

![An image of a village, its Marigold depth map and its uncertainty](../images/marigold-depth.webp)

```csharp
using var pipe = await MarigoldDepthPipeline.FromPretrainedAsync("prs-eth/marigold-depth-v1-1");
using var output = await pipe.GenerateAsync(new MarigoldDepthParameters {
    Image = texture,
});
Texture2D depth = output.ToTexture();
```

## Settings

| Setting | Use |
|---|---|
| `ProcessingResolution` | The default 768 is the size the model was trained on. The longer side of the image is scaled to it. |
| `NumInferenceSteps` | The default of the model is enough. More steps change the result little. |
| `EnsembleSize` | 1 is fastest. 5 to 10 averages several predictions: smoother depth, and an uncertainty map. |
| `OutputUncertainty` | Needs an `EnsembleSize` of 2 or more. |

## Tips

- The depth is relative, from 0 (near) to 1 (far). It is not in meters.
- `ToTexture` and `SaveAsPng` give the depth in gray. `Prediction` holds the values.
