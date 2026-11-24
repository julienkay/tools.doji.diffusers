# Memory options

A pipeline has several large models, and each one can need more GPU memory than a consumer GPU has. diffusers solves this with switches on the pipeline. We copy those switches with the same names, and build each one on a feature of tools.doji.sentis-utils.

| Switch | What it does | diffusers equivalent | Built on |
|---|---|---|---|
| `EnableModelCpuOffload(keepInRam)` | One model on the GPU at a time | `enable_model_cpu_offload` | `ModelOffload` + `ModelRunner.MoveToCpu` |
| `EnableSequentialCpuOffload(keepInRam)` | The GPU holds the weights of a few layers at a time | `enable_sequential_cpu_offload` | sentis-utils `StreamingWorker` |
| `EnableAttentionSlicing(maxScoreBytes)` | Attention scores for a few queries at a time | `enable_attention_slicing` | sentis-utils `Attention.Slice` |
| `EnableFlashAttention()` | Attention in one kernel, scores never in memory | memory-efficient attention backends (xFormers, PyTorch SDPA) | sentis-utils `Attention.UseFlashAttention` |

All of them give the same image, apart from rounding. They trade speed for memory.

## Model CPU offload

**What it does.** Only the model that runs is on the GPU. Before a model runs, the model that ran before it frees its GPU memory. The GPU then needs about the memory of the largest model, not of all of them.

**How.** A shared `ModelOffload` object remembers which `ModelRunner` is on the GPU. When a runner creates its worker, it tells `ModelOffload`, which calls `MoveToCpu()` on the previous one:

- A model in a `ModelFile` disposes its worker. Next time, the worker reads the weights again from the file, or from a RAM copy if `keepInRam` is set (`ModelFile.KeepWeightsInMemory`). The RAM copy makes the move faster.
- A model in memory (a `Model` object) moves its weights back to RAM with `WorkerUtils.DisposeAndMoveWeightsToCpu`, so it can create a worker again.

## Sequential CPU offload

**What it does.** Like model CPU offload, plus each model streams its weights to the GPU layer by layer while it runs. This needs the least GPU memory, but every run moves all weights to the GPU again, so it is slow.

**How.** The runner creates a `StreamingWorker` (sentis-utils) instead of a normal worker, and `RunAsync` runs its `ScheduleIterable()`. This works only for models in a `ModelFile` on `GPUCompute`. Other models fall back to moving as a whole.

## Attention slicing and flash attention

**What they do.** For large images, the attention score matrix (image tokens × image tokens) is the biggest tensor. Slicing computes it a few rows at a time; flash attention never stores it.

**How.** The pipeline calls `SliceAttention` or `UseFlashAttention` on each runner. That first frees the model's worker (`MoveToCpu`), then rewrites the model's attention layers through sentis-utils. The next run creates a worker for the rewritten model.

## Open question

`StreamingWorker` uploads with `ComputeBuffer.SetData`, whose upload memory Unity frees only at the end of the frame or on `GL.Flush()`. In sync mode, or with a large `layersPerFrame`, the upload memory of a whole model can pile up in RAM during one run. This is not measured yet.
