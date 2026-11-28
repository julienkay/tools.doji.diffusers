# FLUX.2 and FLUX.3 from GGUF files

The FLUX.2 [klein] transformer and its Qwen3 text encoder load straight from the GGUF files of llama.cpp and city96's
ComfyUI-GGUF, for example `unsloth/FLUX.2-klein-4B-GGUF` and `unsloth/Qwen3-4B-GGUF`. There is no ONNX export and no
`.sentis` file. This copies diffusers, where `Flux2Transformer2DModel.from_single_file` with a `GGUFQuantizationConfig`
loads such a file and the pipeline takes it as `transformer=`.

```csharp
var transformer = Flux2Transformer.FromSingleFile("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q8_0.gguf");
var textEncoder = TextEncoder.FromSingleFile("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q8_0.gguf");
var pipe = Flux2KleinPipeline.FromPretrained("julienkay/FLUX.2-klein-4B-sentis-uint8", transformer: transformer, textEncoder: textEncoder);
```

The pipeline repository then gives only the tokenizer, the scheduler and the VAE. A project can declare only those
files of it in its model-hub-manifest.json.

## Why

Per-tensor uint8 weights shift the tone of FLUX.2 [klein] images: a few weights, such as the modulation layers, have
outlier values, and one scale per tensor leaves too little precision for the rest. Q8_0 has one scale per 32 values. A
Q8_0 transformer gives the image of its BF16 weights, at about the size of uint8. GGUF files with Q8_0, K-quants and
other types already exist for FLUX.2, so no conversion repository is needed.

## How it is built

- The graphs are built in C# with `FunctionalGraph`, like the GGUF language models of tools.doji.transformers.
  `GgufWeights` of tools.doji.transformers adds each tensor as an external weight: it stays in the file until the
  worker needs it. Quantized linear weights stay in their blocks on the GPU (`BlockQuant` of sentis-utils). F16 and BF16
  linear weights become the F16 format of BlockQuant. F32 tensors stay float32.
- `Flux2Gguf.BuildTransformer` follows diffusers' `Flux2Transformer2DModel`, with the tensor names of Black Forest
  Labs: fused QKV (`double_blocks.N.img_attn.qkv`), `single_blocks.N.linear1` and `linear2`, `*.lin` for the
  modulation. BFL's `final_layer.adaLN_modulation` holds (shift, scale); diffusers' `norm_out` swaps them to (scale,
  shift). The file has no config, so the config comes from the shapes of the tensors. The rotary embedding uses the
  defaults of diffusers: theta 2000, four equal axes.
- The text and image tokens stay in two tensors in all blocks. Every layer except attention works per token. In
  attention, the queries of each stream read the keys and values of both, text first. So no layer needs the number of
  text tokens, and the graph has no slice at a run-time length.
- The text encoder is `LlamaGguf.HiddenStates` of tools.doji.transformers: the Qwen3 layers without a KV cache, up to
  the last of `text_encoder_out_layers`. The graph concatenates their hidden states per token, as diffusers'
  `_get_qwen3_prompt_embeds` does. The layers after the last of them and the head are never read from the file.
- The user does not pass the layers. `TextEncoder.FromSingleFile` opens the file only. The pipeline builds the graph in
  `FromPretrained`, for the `text_encoder_out_layers` of its `model_index.json` (`TextEncoder.SetOutLayers`), before
  anything uses the model. This is the split of diffusers: transformers gives the hidden states, the pipeline picks
  the layers. A text encoder that is not passed to a pipeline has no model and throws when it runs.
- The deferred build lives in diffusers, on `ModelRunner` (a runner made without a model, which gets its file later).
  A base-model class in tools.doji.transformers, like transformers' `Qwen3Model`, would give the same API. It waits
  until another package needs one.
- The transformer reads no `transformer/config.json`: the shapes of the tensors give each value that
  `Flux2TransformerConfig` holds. diffusers' `from_single_file(config=...)` is for values that the file does not give.
  Add it when a model needs such a value, for example another rope theta.

## One builder per model family

Each model family gets a builder like `Flux2Gguf`, which maps the original tensor names of its GGUF files to the graph
of the diffusers model, as diffusers' `convert_*_checkpoint_to_diffusers` maps them to diffusers names. Add a family
when it is needed, and write down here its names and any change of their order.

| Family | Builder | Tensor names | Changes |
|---|---|---|---|
| FLUX.2 transformer | `Flux2Gguf.BuildTransformer` | Black Forest Labs | fused QKV split per stream; `final_layer.adaLN_modulation` is (shift, scale) |
| Qwen3 text encoder | `Flux2Gguf.BuildTextEncoder` with `LlamaGguf.HiddenStates` | llama.cpp (`blk.N.attn_q`, ...) | none |
| FLUX.3 transformer | `Flux3Gguf.BuildTransformer` | Black Forest Labs, with or without the prefix `model.diffusion_model.` | `ref_time_in` is diffusers' `target_timestep_embedder`; `final_layer.adaLN_modulation` is (shift, scale) |
| Qwen3-VL text encoder | `Flux3Gguf.BuildTextEncoder` with `LlamaGguf.HiddenStates` | llama.cpp, architecture `qwen3vl` | none |
| FLUX.2 / FLUX.3 VAE decoder | `Flux2VaeSafetensors.Build` (`.safetensors`, not GGUF) | diffusers or Black Forest Labs (`ae.safetensors`) | BFL's up blocks count from the last; its attention weights are 1x1 convolutions |

## FLUX.3 [klein]

`AtomicChat/FLUX-3-Image-Klein-GGUF` has the transformer and the text encoder as GGUF files and the VAE as
`vae/ae.safetensors`, in one repository. `Flux3KleinPipeline.FromSingleFile` loads all three from it, with the
tokenizer from the GGUF metadata of the text encoder:

```csharp
var pipe = Flux3KleinPipeline.FromSingleFile("AtomicChat/FLUX-3-Image-Klein-GGUF",
    "FLUX-3-Image-Klein-Q8_0.gguf", "text_encoders/Qwen3-VL-4B-Instruct-Q8_0.gguf", "vae/ae.safetensors");
```

- The pipeline is diffusers' modular `Flux3DistilledModularPipeline` (there is no classic pipeline class), without the
  prompt upsampler and reference images. Its defaults are those of the diffusers blocks: 16 steps, a static shift of
  6.93, the hidden states of layers 4, 8, ..., 32, and the prompt in the Qwen3-VL chat template, right-padded to a
  multiple of 80 tokens.
- The transformer is a flow map: each step also gets the timestep it jumps to (the next one, 0 after the last).
- The positions of the padding are 1, as the transformers version that FLUX.3 was trained with gives them. The
  attention mask still uses the index of each token, so `LlamaGguf.HiddenStates` takes `positionIds` apart from the
  mask.
- Qwen3-VL runs as a text model only: with the same position on all three axes, its multimodal rotary embedding is
  the plain rotary embedding, and deepstack is not used for text.
- The VAE is `AutoencoderKLFlux2`, the VAE of FLUX.2. Its `.safetensors` file has no GGUF quantization, so
  `SafetensorsWeights` reads F32, F16 and BF16 tensors as float32. The graph undoes the batch norm and the 2x2 patches
  of the latents before the decoder, as the ONNX export of the FLUX.2 VAE does.
- The 2x2 patches are undone with `PixelShuffle` of sentis-utils, not `Functional.PixelShuffle` of Inference Engine.
  The latter uses the DCR order of ONNX `DepthToSpace`, not the order of torch's `pixel_shuffle`, and gives a grid of
  16-pixel squares on the image. The two orders agree when the output has one channel, so the tiny VAE has two latent
  channels.

## Differences from diffusers

- diffusers dequantizes each GGUF weight before its matmul. Here, the BlockQuant layers read the blocks directly.
- Only FLUX.2 [klein] (no guidance embedding) and the step-distilled FLUX.3 [klein] are supported.

## Tests

`TinyFlux2GgufTest` runs the transformer of the tiny FLUX.2 pipeline from a GGUF file with BFL names, and a tiny
random Qwen3 text encoder from a GGUF file with llama.cpp names, against diffusers and transformers. Each has an F32
file and a Q8_0 file. The references of the Q8_0 files come from diffusers and transformers with the values the files
hold, so the tests check the Q8_0 kernels too. The files are in `julienkay/tiny-flux2-klein-pipe-gguf`, and the tests
load them through AI Model Hub with `FromSingleFile`. `tools/tiny_pipelines/make_tiny_gguf.py` writes the files
(`write <out>`), uploads them (`upload <out>`), and writes the reference data. It checks that its BFL names give the
weights back through diffusers' own converter.

`TinyFlux3GgufTest` does the same for FLUX.3: a tiny random `Flux3Transformer2DModel` with BFL names, a tiny random
Qwen3-VL language model with the vocabulary of Qwen3-VL, a tiny random `AutoencoderKLFlux2` with both sets of names,
and the whole pipeline against the steps of diffusers' modular pipeline, with the Qwen3 tokenizer of the tiny FLUX.2
pipeline. `tools/tiny_pipelines/make_tiny_flux3_gguf.py` writes the files and the reference data. The files are in
`julienkay/tiny-flux3-klein-pipe-gguf` (`write <out>`, `upload <out>`).
