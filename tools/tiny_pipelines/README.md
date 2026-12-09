# Tiny pipelines

`make_tiny_pipelines.py` builds the tiny random-weight pipelines of the tests and their reference data in
`tools.doji.diffusers/Tests/Editor/Resources`. Each pipeline has the dummy components of an official
diffusers fast test (diffusers 0.43.0), exported to ONNX:

| Name   | Official test                                                        | Repository                                    |
|--------|----------------------------------------------------------------------|-----------------------------------------------|
| `sd`   | `tests/pipelines/stable_diffusion/test_stable_diffusion.py`          | `doji-tech/tiny-stable-diffusion-1-pipe-onnx`  |
| `sd2`  | `tests/pipelines/stable_diffusion_2/test_stable_diffusion.py`        | `doji-tech/tiny-stable-diffusion-2-pipe-onnx`  |
| `sdxl` | `tests/pipelines/stable_diffusion_xl/test_stable_diffusion_xl.py`    | `doji-tech/tiny-stable-diffusion-xl-pipe-onnx` |
| `flux2` | `tests/pipelines/flux2/test_pipeline_flux2_klein.py`                | `doji-tech/tiny-flux2-klein-pipe-onnx`         |

optimum cannot export FLUX.2, so `export-flux2` exports it with `tools/flux2/flux2_onnx.py` (torch.onnx and
onnxscript), in the `.venv` environment. Its tokenizer is the real one of `black-forest-labs/FLUX.2-klein-4B`.

The C# pipelines follow the diffusers release in `requirements.txt`. To move to a newer release, update
the pins, the dummy components and the expected slices in the script, then run all steps again.

## Environments

diffusers 0.43 needs transformers 5 and huggingface-hub 1 or later. optimum-onnx still needs transformers 4
and huggingface-hub 0.x. So the script runs in two virtual environments:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
python -m venv .venv-export
.venv-export/Scripts/python -m pip install -r requirements-export.txt
```

## Steps

```powershell
.venv/Scripts/python make_tiny_pipelines.py save <work>/torch
.venv-export/Scripts/python make_tiny_pipelines.py export <work>/torch <work>/onnx
.venv/Scripts/python make_tiny_pipelines.py export-flux2 <work>/onnx
.venv/Scripts/python make_tiny_pipelines.py references --onnx-root <work>/onnx
.venv/Scripts/python make_tiny_pipelines.py upload <work>/onnx
```

1. `save` builds the dummy pipelines in torch and saves them in a layout that transformers 4 can read.
2. `export` exports them to ONNX with optimum, and `export-flux2` exports `flux2`.
3. `references --onnx-root` checks that each ONNX model computes what its torch model computes, and that the
   diffusers pipeline gives the official expected slice. It writes the reference data.
4. `upload` uploads the exports and prints the commit of each repository. Put these commits in `PIPELINES`
   in the script and in `projects/Diffusers/ProjectSettings/Packages/tools.doji.model-hub/model-hub-manifest.json`.
   Then run `references` without `--onnx-root` to make the data from the uploaded files.

## Pipelines in diffusers' own format

`make_tiny_safetensors.py` builds the Marigold depth and SDXL ControlNet pipelines in diffusers' own format
(`.safetensors`), which the package builds in C#, and their reference data:

```powershell
.venv/Scripts/python make_tiny_safetensors.py save <work>/safetensors
.venv/Scripts/python make_tiny_safetensors.py references <work>/safetensors
.venv/Scripts/python make_tiny_safetensors.py upload <work>/safetensors
```

## RD Flow 64

`make_tiny_rd_flow.py` builds a tiny random RD Flow 64 (`doji-tech/tiny-rd-flow-64`) with the code of rdflow, which is
not on PyPI. Pass a checkout of github.com/Retro-Diffusion/rd-flow-64 at the commit `RDFLOW_COMMIT` of the script:

```powershell
.venv/Scripts/python make_tiny_rd_flow.py write <work>/rd-flow <rd-flow-64 checkout>
.venv/Scripts/python make_tiny_rd_flow.py upload <work>/rd-flow
```

`upload` prints the commit of each repository. Pin these commits in the companion project's AI Model Hub manifest
(`projects/Diffusers/ProjectSettings/Packages/tools.doji.model-hub/model-hub-manifest.json`).
