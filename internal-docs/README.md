# Design documents

These documents describe how the package works and why, in simple terms: what a feature does, which well-known approach it copies, and how it is built on Unity Inference Engine (formerly Sentis). They are not work plans: a plan belongs in a pull request or an issue, not here.

| Document | Subject |
|---|---|
| [pipelines.md](pipelines.md) | How a pipeline is put together: models, schedulers, one code path for sync and async, loading through AI Model Hub |
| [memory-options.md](memory-options.md) | Model CPU offload, sequential CPU offload, attention slicing, flash attention |
| [gguf.md](gguf.md) | The FLUX.2 transformer and its text encoder from GGUF files |
| [pipelines.md#rd-flow-64](pipelines.md#rd-flow-64) | RD Flow 64, a port of rdflow: the drawing model, the CPU sampler and palette, the prompt reader from GGUF |

The Inference Engine features these build on (ModelFile, StreamingWorker, Attention, ...) are described in `internal-docs/` of `G:\Unity\tools.doji.sentis-utils`.
