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
