# Pipelines

## What it is

A pipeline turns a prompt (and maybe an image) into an image. It is a port of Hugging Face **diffusers**: the same class names (`StableDiffusionPipeline`, `StableDiffusionXLPipeline`, `Flux2KleinPipeline`, `MarigoldDepthPipeline`, ...), the same schedulers (`EulerDiscreteScheduler`, `DDIMScheduler`, `FlowMatchEulerDiscreteScheduler`, ...), and the same default parameters. When in doubt, the diffusers Python code is the reference, and a method often names the diffusers function it ports (`_pack_latents`, `_prepare_latent_ids`, ...).

## The parts

- **Models.** Each neural network of a pipeline (text encoder, UNet or transformer, VAE decoder and encoder, ControlNet) is a `ModelRunner`. It owns one Inference Engine `Worker` and creates it only when the model first runs, so weights go to the GPU only when needed.
- **Scheduler.** Plain C# math on tensors: it makes the list of timesteps and, at each step, computes the next latents from the model's prediction. Like diffusers, each scheduler reads its `scheduler_config.json`.
- **Pipeline.** `DiffusionPipeline` holds the models and the scheduler and runs the loop: encode the prompt, then for each timestep run the denoiser and the scheduler step, then decode the latents with the VAE.

## One code path for sync and async

Unity code wants both a blocking call (`Generate`) and one that spreads the work over frames (`GenerateAsync`). Each pipeline writes the generation once, as an async method with a `sync` flag:

- With `sync: true`, nothing really awaits: every task is already complete when it returns, and `SyncTask.Run` takes the result.
- With `sync: false`, `ModelRunner.RunAsync` runs the model with Inference Engine's `ScheduleIterable()` and yields to the next frame every `layersPerFrame` layers, so the game keeps rendering while a model runs.

`ModelRepository` follows the same rule for loading: in sync mode, every file read is complete at once.

## Loading

`FromPretrained` / `FromPretrainedAsync` open the model repository through **AI Model Hub** (`ModelRepository`), which downloads or finds the files, like diffusers' `from_pretrained` uses the Hugging Face Hub cache. For each part (for example `unet`), it takes `{part}/model.sentis` if the project has it, which loads as it is, and otherwise `{part}/model.onnx`, which AI Model Hub converts. A `.sentis` model opens as a `ModelFile`, so its weights stay in the file until the worker needs them.

## Single-file SDXL checkpoints

`StableDiffusionXLPipeline.FromSingleFile` loads an original Stability AI checkpoint, like diffusers' `from_single_file`. The model builders (`UnetGraph`, `VaeDecoderGraph`, `ClipTextGraph`) build each model as a functional graph on `IWeights`, and ask for the tensor names of diffusers. `RenamedWeights` with `StabilityNames` gives them the tensors of the file: the inverse of the `convert_ldm_*` and `convert_open_clip_checkpoint` functions of diffusers' `loaders/single_file_utils.py`. The GGUF and `.safetensors` loaders use the same pattern (see [gguf.md](gguf.md)).

Not like diffusers:

- diffusers finds the model type in the checkpoint and fetches the matching config repository. Here the caller names the config repository, by default `stabilityai/stable-diffusion-xl-base-1.0`.
- The OpenCLIP text encoder takes its pooled output at the highest token id, as transformers does for configs with `eos_token_id` 2, which all SDXL configs have. Other values throw.

## Not like diffusers

- Models are ONNX or `.sentis` exports, not PyTorch modules. Export scripts are in `tools/` (for example `tools/flux2/`), and a pipeline expects the input and output names of those exports.
- `StreamDiffusion` is an experimental port of the StreamDiffusion real-time pipeline. Its `SimilarImageFilter` skips frames that look like the last one.
- `EulerAncestralDiscreteScheduler` accepts `prediction_type: sample` and uses the model output as the predicted original sample, like `EulerDiscreteScheduler`. diffusers raises `NotImplementedError` there.

## diffusers' own format

A part without a `.sentis` or `.onnx` file loads from its `.safetensors` weights (`DiffusersWeights`): the UNet, the VAE decoder and encoder, the CLIP text encoders and the ControlNet. The graph builders are the same as for single-file checkpoints, with the tensor names as they are.

A UNet built from `.safetensors` upsamples to the size of the skip connection, like diffusers' `upsample_size`, so latents need not be a multiple of the UNet's downsampling factor. The UNet of an ONNX export doubles the size, so with such latents it fails.

Not like diffusers: the loader takes the `fp16` variant of a part when the repository has it (`diffusion_pytorch_model.fp16.safetensors`, `model.fp16.safetensors`), without a `variant` argument. The weights stay in float16 on the GPU either way.

## ControlNet

`StableDiffusionXLControlNetPipeline` ports diffusers' pipeline with one `ControlNetModel`. `ControlNetGraph` builds the ControlNet from the down and mid blocks of `UnetGraph` (`UnetBlocks`). The UNet then needs the inputs `down_block_additional_residual_{i}` and `mid_block_additional_residual`, so it loads from `.safetensors` weights or a single-file checkpoint (`FromSingleFile`), not from ONNX or `.sentis` exports.

Not like diffusers: one ControlNet per pipeline, not a `MultiControlNetModel`; the conditioning image is a tensor in [0, 1], not a PIL image.

## Marigold

`MarigoldDepthPipeline` ports diffusers 0.43's pipeline for `prs-eth/marigold-depth-v1-1` and other Marigold depth models in diffusers' format (DDIM or LCM). `MarigoldImageProcessor` resizes on the CPU with the weights of `torch.nn.functional.interpolate`, antialiasing included, so the preprocessed image matches diffusers.

Not like diffusers:

- The ensembling aligns the predictions with the same cost and the same BFGS solver (`Bfgs`, a port of scipy's BFGS with its MINPACK line search), but computes the cost in double precision. diffusers computes it in float32: scipy's finite-difference step (1.5e-8) is below float32 precision, so most of its gradients are 0 or come from rounding. When the MINPACK line search fails, scipy tries a second line search; `Bfgs` stops there.
- The output is the prediction tensor (`output_type="pt"`), and `Uncertainty` holds the uncertainty. There is no `output_latent` and no color map.

## RD Flow 64

`RDFlowPipeline` ports the `Pipeline` of rdflow (github.com/Retro-Diffusion/rd-flow-64), not a diffusers pipeline: diffusers has no RD Flow. It stands apart from `DiffusionPipeline`: no VAE, no scheduler class.

- **Drawing model.** `RDFlowGraph` builds rdflow's `PixelFlowModel` from `rd-flow-64.safetensors` with `SafetensorsWeights`. The float16 weights stay float16 on the GPU; the math is float32. rdflow refuses float16 activations (they overflow), so the graph has none.
- **Palette tokens.** rdflow leaves the palette tokens out before it has a palette. The graph always has them; without a palette every slot is masked out of the keys. No other token sees them, so the result is the same, and one graph serves every step.
- **Sampler.** `RDFlowPipeline.GenerateAsync` runs flow.py's `sample` on the CPU: Euler steps, guidance, the palette extracted from the model's guess at t = 0.6 (`RDFlowPalette.Extract`, numpy's binning and k-means in double), the pointer expectation and the commit of sure pixels. The images are small (64 x 64 x 4 values), so the readback each step is cheap.
- **Prompt reader.** `RDFlowGraph.BuildTextEncoder` builds the first 27 layers of the Qwen3-VL language model from a GGUF file (`LlamaGguf.HiddenStates` of tools.doji.transformers), then the final norm and rdflow's RMS norm without weight. The caption goes in without a chat template.

Not like rdflow:

- The prompt reader comes from a GGUF file (by default Q8_0), not from the bfloat16 `text_encoder/` of the repository, and its output is not rounded to bfloat16.
- The noise comes from `System.Random` (Box-Muller), not from torch: the same seed gives another image. `RDFlowParameters.Noise` takes rdflow's noise.
- The palette extraction is exact (`ExtractPalette_MatchesRdflow`), but it bins colours, so a small numeric drift of the steps before it can change a colour. With the tiny random test model that changes the whole image; the tests compare the steps before it, and a run with a locked palette.
- No caption writer (`--expand`), no `compile`, no device placement: one backend for both models.
