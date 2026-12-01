# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

## [0.4.0] - Unreleased

### Added

- `GuidanceRescale` works in all pipelines (`rescale_noise_cfg` of diffusers). Before, the parameter had no effect.
- `GenerateAsync` for all pipelines, including the SDXL img2img pipeline.
- Pipelines load repositories of `.sentis` files, such as `julienkay/FLUX.2-klein-4B-sentis-uint8`, as they are: each part is `{part}/model.sentis` or `{part}/model.onnx`, and the `.sentis` file wins when the project has both. A part with neither fails with a message that names both files.
- `FromPretrained` reads each weight from its file straight to the GPU, so the weights are not in RAM. FLUX.2 [klein] 4B loads in about 6 s instead of 20 s, and its pipeline uses about 1 GB of RAM instead of 5–10 GB.
- `DiffusionPipeline.EnableModelCpuOffload`, which keeps one model on the GPU at a time, like diffusers' `enable_model_cpu_offload`. FLUX.2 [klein] 4B then needs about 5 GB of GPU memory instead of 12 GB. The models reload from their files, which takes about 5 s per image when the files are in the system's file cache. `EnableModelCpuOffload(keepInRam: true)` keeps the weights in RAM instead, for slow disks.
- `DiffusionPipeline.EnableSequentialCpuOffload`, like diffusers' `enable_sequential_cpu_offload`: each model streams its weights to the GPU layer by layer while it runs. The denoising steps of FLUX.2 [klein] 4B then need about 2 GB of GPU memory, and an image takes about 18 s instead of 14 s on an RTX 3060. The decoding of the latents needs the most GPU memory.
- `DiffusionPipeline.EnableAttentionSlicing`, like diffusers' `enable_attention_slicing`: each attention computes its scores for a few queries at a time, with the same image. With VAE tiling and sequential offload, a 1024×1024 FLUX.2 [klein] image needs about 4 GB of GPU memory instead of 8 GB, at the same speed.
- `DiffusionPipeline.EnableFlashAttention`, like diffusers' memory-efficient attention: each attention runs a flash attention kernel that never holds its scores in memory, with the same image. A 1024×1024 FLUX.2 [klein] image is about 6% faster than with attention slicing on an RTX 3060, and needs a little less GPU memory.
- `VaeDecoder.UseTiling` and `TileSize`, like diffusers' `enable_tiling`: large latents are decoded in overlapping tiles that are blended. With 512 px tiles, decoding a 1024×1024 FLUX.2 [klein] image needs about 7.4 GB of GPU memory instead of 9.9 GB.
- A model sends its weights to the GPU when it first runs, not when it is created, so offload enabled after `FromPretrained` lowers the GPU memory from the start.
- The model runners (`TextEncoder`, `Unet`, `VaeDecoder`, `Flux2Transformer`) take a `ModelFile` of `tools.doji.sentis-utils`. The runner disposes the file.
- `Flux2Transformer.FromSingleFile` loads the FLUX.2 [klein] transformer from a GGUF file with the tensor names of Black Forest Labs, for example `flux-2-klein-4b-Q8_0.gguf` of `unsloth/FLUX.2-klein-4B-GGUF`, as diffusers' `from_single_file` with a `GGUFQuantizationConfig`. `TextEncoder.FromSingleFile` loads its Qwen3 text encoder from a GGUF file of llama.cpp, for example `Qwen3-4B-Q8_0.gguf` of `unsloth/Qwen3-4B-GGUF`. The pipeline builds the text encoder for the `text_encoder_out_layers` of its `model_index.json`, and the layers after the last of them are not read. Both load through AI Model Hub. Quantized linear weights stay quantized on the GPU. Q8_0 weights do not shift the tone of the image, which the per-tensor uint8 weights of `julienkay/FLUX.2-klein-4B-sentis-uint8` do. Depends on `tools.doji.formats.gguf`.
- `Flux2KleinPipeline.FromPretrained` and `FromPretrainedAsync` take a `transformer` and a `textEncoder`, as diffusers' `from_pretrained` does. The repository then needs no files of these parts.
- `Flux3KleinPipeline`, the text-to-image pipeline of the step-distilled FLUX.3 [klein] models, as diffusers' `Flux3DistilledModularPipeline` without the prompt upsampler and without reference images. `Flux3KleinPipeline.FromSingleFile` loads it from one repository with GGUF and `.safetensors` files, for example `AtomicChat/FLUX-3-Image-Klein-GGUF`: the transformer and the Qwen3-VL text encoder from GGUF files, the tokenizer from the GGUF file of the text encoder, and the VAE from `vae/ae.safetensors`. `Flux3Transformer.FromSingleFile` loads the transformer (`Flux3Transformer2DModel`) alone. `Flux2Transformer.FromSingleFile` rejects a FLUX.3 file with a message that names `Flux3Transformer`.
- `VaeDecoder.FromSingleFile` loads the VAE decoder of FLUX.2 and FLUX.3 (`AutoencoderKLFlux2`) from a `.safetensors` file, with the tensor names of diffusers or of Black Forest Labs (`ae.safetensors`). F16 and BF16 weights stay float16 on the device. Depends on `tools.doji.formats.safetensors`.
- `TextEncoder.FromSingleFile` loads the Qwen3-VL text encoder of FLUX.3 [klein] from a GGUF file of llama.cpp (architecture `qwen3vl`). `TextEncoder.ExecuteAsync` takes `positionIds`.
- `StableDiffusionXLPipeline.FromSingleFile` and `FromSingleFileAsync` load an SDXL checkpoint in one `.safetensors` file with the tensor names of Stability AI, for example `Juggernaut-XI-byRunDiffusion.safetensors` of `RunDiffusion/Juggernaut-XI-v11`, as diffusers' `from_single_file` does. The UNet, the VAE decoder and both text encoders come from the file. The configs, the tokenizers and the scheduler come from the diffusers repository `config`, by default `stabilityai/stable-diffusion-xl-base-1.0`. Only its json and txt files download. F16 weights of the linear layers stay float16 on the device.
- Pipelines load parts in diffusers' own format: a part without a `.sentis` or `.onnx` file loads from its `.safetensors` weights. This works for the UNet, the VAE encoder and decoder, the CLIP text encoders and the ControlNet. The loader takes the `fp16` variant when the repository has it. A UNet built from `.safetensors` weights takes latents of any size, as diffusers' `upsample_size` does.
- `StableDiffusionXLControlNetPipeline` runs a `ControlNetModel`, as diffusers' pipeline does with one ControlNet. `ControlNetModel.FromPretrained` loads a ControlNet in diffusers' format, for example `diffusers/controlnet-canny-sdxl-1.0`. The pipeline supports `ControlnetConditioningScale`, `GuessMode`, `ControlGuidanceStart` and `ControlGuidanceEnd`. The UNet must come from `.safetensors` weights or from a single checkpoint file: `StableDiffusionXLControlNetPipeline.FromSingleFile` loads it from one Stability AI checkpoint.
- `MarigoldDepthPipeline` predicts depth from an image, as diffusers' `MarigoldDepthPipeline` does, for example with `prs-eth/marigold-depth-v1-1`. It supports `EnsembleSize`, `EnsemblingOptions`, `BatchSize` (the number of predictions per model run), `ProcessingResolution`, `MatchInputResolution`, `ResampleMethodInput`, `ResampleMethodOutput` and `OutputUncertainty`. `MarigoldDepthOutput.Uncertainty` holds the uncertainty of an ensemble. The ensembling aligns the predictions in double precision.
- `AutoPipelineForText2Image` and `AutoPipelineForImage2Image` load the pipeline that the `model_index.json` of a model names, like diffusers. `FromPipe` makes a pipeline from the models of another pipeline and loads nothing else, like diffusers' `from_pipe`.
- Each pipeline family has its own parameters class: `Text2ImageParameters`, `Image2ImageParameters`, `StableDiffusionXLParameters`, `StableDiffusionXLImg2ImgParameters`, `StableDiffusionXLControlNetParameters` and `MarigoldDepthParameters`. A pipeline takes its own class or a base class of it, and rejects other classes with an `ArgumentException`. The pipeline works on a copy, so the same object can run again.
- `Generate` and `GenerateAsync` return an output that owns its tensors: `ImagePipelineOutput` (`Images`) or `MarigoldDepthOutput` (`Prediction`, `Uncertainty`). Dispose it when done. `ToTexture`, `EncodeToPng` and `SaveAsPng` convert an image. `Metadata` holds the model, the pipeline, the scheduler and the parameters of the run, with the seed and the defaults filled in.
- `Prompt` and `NegativePrompt` are a `PromptInput`: a `string`, or a batch of prompts as a `List<string>` or a `string[]`. A batch keeps a reference to the list, so a program can fill the same list again for each run. `NegativePrompt` takes one prompt for all images, or one per prompt. The metadata writes a batch as a JSON array, as diffusers takes it.
- `Image` of the image parameters takes a `Texture` or a `Tensor<float>`.
- `PngMetadata.Read` reads the metadata of a PNG file. `SaveAsPng` writes it into an `iTXt` chunk.
- `DiffusionPipeline.EnableVaeTiling`, like diffusers' `enable_vae_tiling`.
- `EulerAncestralDiscreteScheduler` accepts `prediction_type: sample`. diffusers raises an error there.
- `EulerDiscreteScheduler` supports `rescale_betas_zero_snr`.

### Changed

- In the Editor, a load of a model that the project does not have opens the load prompt of AI Model Hub instead of failing. The prompt offers only the files that the load reads: for a pipeline repository, `model_index.json`, the configs, the tokenizer files and one model file per part, without PyTorch weights, `safety_checker`, parts passed in, or `vae_encoder` for txt2img. For `FromSingleFile`, only the named files. Async loads wait for the download. Sync loads fail at once and load after the download. Before, the load failed, and you added the model to a manifest by hand.
- `FromPretrained` and `FromPretrainedAsync` take the path of a folder on this device, as diffusers' `from_pretrained(path)` does. The folder needs `.sentis` files.
- Models are delivered by AI Model Hub (`tools.doji.model-hub`). The package declares no model: list the models in the project's AI Model Hub manifest.
- Added `FromPretrainedAsync` to all pipelines. `FromPretrained` now loads through AI Model Hub without waiting.
- Models are named by their Hugging Face repo id, a `string` such as `"julienkay/sd-turbo"`. `DiffusionPipeline.ModelInfo` is now `ModelId`, a `string`.
- Depends on `com.unity.ai.inference` 2.6.1 and Unity 6000.3.
- Each pipeline implements its steps once. `Generate` runs them synchronously, `GenerateAsync` yields to the main thread while the models run.
- `EncodePrompt` returns the positive and the negative embeddings separately, as diffusers' `encode_prompt` does. The denoising loop concatenates them.
- `Scheduler.Timesteps` is a `float[]` for all schedulers.
- `ModelRunner` has `Inputs` and `Outputs` instead of `Model`, and `ModelOutput.GetOutputs` takes the outputs instead of the model.
- The callback runs after every denoising step.
- `VaeEncoder` is a property of `DiffusionPipeline`. `StreamDiffusion` uses the encoder of its pipeline.
- The SDXL pipelines share the base class `StableDiffusionXLPipelineBase`.
- `VaeImageProcessor` resizes an image whose size is not a multiple of the VAE scale factor down to the next multiple, as diffusers does. Before, it threw a `NotImplementedException`.
- `TextEncoder` output 0 of a CLIP text encoder built from `.safetensors` weights is `last_hidden_state`, as in the ONNX exports.
- A `model_index.json` with an unknown pipeline class, and the conversion of a pipeline to a type that it cannot become (`PipelineUtils`), throw a `NotSupportedException`. Before, they threw a `NotImplementedException`.

- The metadata key `sampler` is now `scheduler`. The package version in the metadata comes from the assembly, so it also works in IL2CPP and WebGL players. Before, it read the version from the assembly file, which players do not have.
- The Basic Stable Diffusion sample uses `AutoPipelineForImage2Image` and `AutoPipelineForText2Image.FromPipe`.

### Removed

- `StableDiffusion`, the wrapper that rendered to a `RenderTexture`. Use `AutoPipelineForText2Image` or `AutoPipelineForImage2Image`, and `ToTexture` of the output.
- `Parameters`, the one parameters class of all pipelines. Use the parameters class of the pipeline.
- `DiffusionPipeline.FromPretrainedImg2Img`, `FromPretrainedImg2ImgAsync` and `As<T>`. Use `AutoPipelineForImage2Image` and `FromPipe`.
- `GetMetadata`. Use `Metadata` of the output.
- `PNGUtils` and the dependency on `tools.doji.pngcs`. Use `SaveAsPng` and `PngMetadata`.
- `ITxt2ImgPipeline`, `IImg2ImgPipeline` and `IControlnetPipeline`. Use `IText2ImagePipeline` and `IImage2ImagePipeline`.
- The `Generate` overloads with single arguments, for example `Generate(string prompt, ...)`. Pass a parameters object.
- `MarigoldDepthPipeline.Uncertainty`. Use `MarigoldDepthOutput.Uncertainty`.
- The `*Async` partial classes of the pipelines, `SchedulerFloat`, `SchedulerInt`, `Scheduler.GetTimesteps` and the scheduler enumerator. Use `Scheduler.Timesteps`.
- The `Project Settings > Diffusers > Model Hub` page, its downloader and the conversion window. Use `Window > AI Model Hub`.
- Loading models from `Resources` and `StreamingAssets`.
- Public `FromPretrained` methods of `Unet`, `TextEncoder`, `VaeEncoder`, `VaeDecoder` and `Scheduler`.
- `DiffusionModel`, with its model constants, `ValidatedModels` and repository path constants. Pass the repo id as a `string`. The AI Model Hub manifest lists the models a project uses.
- The `NonZero` extension method, which was not implemented. Use `Ops.NonZero` of `tools.doji.sentis-utils`.

### Fixed

- `StableDiffusionXLControlNetPipeline` frees the ControlNet residuals of each step after the UNet ran. Before, it kept the residuals of all steps until the end of the image, so large images ran out of GPU memory.
- With `EnableModelCpuOffload` or `EnableSequentialCpuOffload`, the UNet and the ControlNet stay on the GPU together, as in diffusers. Before, each step moved both of them to the GPU again.
- `timestep_spacing: trailing` gives as many timesteps as inference steps, as diffusers does. Before, the schedulers added a timestep of -1 when the number of training timesteps was a multiple of the number of steps, so DDIM failed with an `IndexOutOfRangeException`.
- `rescale_betas_zero_snr: true` gives the betas of diffusers. Before, it read past the end of an array, so DDIM, Euler and LCM failed when they were created.
- The imported "Basic Stable Diffusion Sample" did not compile: its runtime assembly definition was outside the sample folder, so the import left it out. Each sample now has its own assembly and namespace: `Doji.Diffusers.Samples.BasicStableDiffusion` (namespace `Doji.AI.Diffusers.Samples.BasicStableDiffusion`) and `Doji.Diffusers.Samples.StreamDiffusionDemo`.
- `StableDiffusionXLImg2ImgPipeline` uses the negative aesthetic score for the negative added time ids. Before, it ignored the negative time ids.
- `EncodePrompt` takes the batch size from its prompt, or from the given prompt embeddings, as diffusers' `encode_prompt` does. Before, it used the batch size of the last `Generate` call, so a call on its own (for example from `StreamDiffusion`) could use the wrong one.
- The SDXL pipelines follow `encode_prompt` of diffusers 0.43. They no longer replace given pooled prompt embeddings, no longer fail without classifier-free guidance (`guidanceScale` of 1 or less), and keep a copy of the negative prompt embeddings. Before, the next flush freed the tensor that the text encoder still owned.
- A batch of prompts counted as one prompt. All text-to-image and image-to-image pipelines now make an image for each prompt of a batch, and `NumImagesPerPrompt` images for each prompt, in the order of diffusers.
- `StableDiffusionPipeline` and `StableDiffusionXLPipeline` sized the latents for a VAE scale factor of 8. They now use the factor of the model's VAE config.
- The SDXL pipelines freed the zero negative prompt embeddings before the denoising loop used them, so a run read freed memory: results changed between runs, and the CPU backend returned infinite values.
- `UnetConfig` reads `attention_head_dim` and `transformer_layers_per_block` given as one number, as diffusers allows.
- `Unet` supports UNets whose `timestep` input is a scalar, as optimum exports them.
- `Unet` finds its `timestep` input by name. Before, it used the second input, so a model with another input order failed the data type check.
- `Unet`, `TextEncoder`, `VaeEncoder` and `VaeDecoder` throw an `ObjectDisposedException` for a disposed input. Before, the model read freed memory and returned wrong values with no error.
- `VaeEncoder` supports encoders exported by optimum, which output `latent_parameters` instead of `latent_sample`. It uses the mean of the latent distribution.
- `StableDiffusionImg2ImgPipeline` replaced the `Ops` instance that it shares with its scheduler, so the noise that the scheduler added to the image latents was never computed. The denoising loop started from zero latents in the first run and from stale memory in later runs.
- The img2img pipelines compute their timesteps as diffusers' `get_timesteps` does, and set the begin index of schedulers that have one (`EulerDiscreteScheduler`, `EulerAncestralDiscreteScheduler`, `LCMScheduler`). Before, `StableDiffusionImg2ImgPipeline` added `steps_offset` to the step count, which gave the wrong first timestep.
- `StableDiffusionXLImg2ImgPipeline` called its callback only with a strength of 1, and changed `NumInferenceSteps` of the given parameters.
- The img2img pipelines accept input images of any size that is a multiple of the VAE scale factor. Before, they accepted only 512x512 images.
- `StableDiffusionImg2ImgPipeline` and `StableDiffusionPipeline` scale the latents with the VAE `scaling_factor` before decoding, as the SDXL pipelines do. `StableDiffusionImg2ImgPipeline.GenerateAsync` uses the preprocessed image and encodes the prompt before the image, as diffusers does.

### Tests

- The tests use tiny random-weight pipelines instead of the full Stable Diffusion models. Each one has the dummy components of an official diffusers 0.43 fast test for SD 1.x, SD 2.x and SDXL, exported to ONNX (`julienkay/tiny-stable-diffusion-1-pipe-onnx`, `-2-pipe-onnx`, `-xl-pipe-onnx`). The tests compare each step, the image and each component with the diffusers library, and the image with the expected slice of the official test, at its tolerance. `tools/tiny_pipelines/make_tiny_pipelines.py` makes the pipelines and the reference data.
- Img2img tests for the three tiny pipelines: the VAE encoder against onnxruntime, the timesteps against diffusers, and the output size and determinism. The noise of the Unity RNG differs from torch, so the output image is not compared with diffusers.

## [0.3.6] - 2026-02-20

### Changed

- Updated Sentis dependency to v2.5.0

### Fixed

- Fixed errors preventing build

## [0.3.4] - 2025-04-04

## [0.3.3] - 2025-04-04

### Changed

- Changed the dependency version of tools.doji.transformers from 0.1.2 to 0.1.3

## [0.3.2] - 2025-04-01

### Changed

- Update Sentis to v2.1.2

## [0.3.1] - 2024-03-26

### Fixed

- Use a Resources folder inside the project folder instead, to make model download work when package is immutable

## [0.3.0] - 2024-03-26

### Added

- Support for Turbo models (SDXL Turbo & SD Turbo)
- An EulerAncestralDiscreteScheduler implementation
- Async pipeline methods
- Convert diffusion pipeline models from .onnx to .sentis and load from StreamingAssets
- Image-to-image pipelines for existing models

## [0.2.0] - 2024-03-02

### Added

- Support for Stable Diffusion XL
- An EulerDiscreteScheduler implementation
- 'seed' parameter for deterministic generation
- Saving parameters (prompt, seed, model, etc.) as PNG metadata

## [0.1.0] - 2024-02-16

### Added

- Support for Stable Diffusion 2.1
- A DDIMScheduler implementation
- Support for negative prompts

### Fixed

- Fix Classifier-Free Guidance not working correctly

## [0.0.0] - 2024-01-29

- Initial Release
- Supports Stable Diffusion 1.5