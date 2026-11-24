# AGENTS.md

`tools.doji.diffusers`: diffusion models for Unity Inference Engine, ported from Hugging Face diffusers: Stable Diffusion, SDXL, img2img, ControlNet, Marigold depth, FLUX.2 klein, and the diffusers schedulers.

Unity 6000.3.8f1 for development; `tools.doji.diffusers/package.json` sets the minimum supported version.

## Layout

From the companion project, the repository root is `../..`.

- `tools.doji.diffusers/`: the UPM package.
  - `Runtime/`: assembly `Doji.Diffusers`, namespace `Doji.AI.Diffusers`. Players compile it, so editor code goes in `Editor/`.
  - `Tests/Editor/`: EditMode tests. Reference data comes from the scripts in `tools/` (for example `tools/tiny_pipelines/`).
  - `Samples~/`: samples.
- `projects/Diffusers/`: the companion project. It references the package with a local `file:` path. Open, test, and build from here.
- `tools/`: Python scripts that export models and make reference data.
- `internal-docs/`: maintainer notes. Start at `internal-docs/README.md`. The Inference Engine features this package builds on are described in `internal-docs/` of `G:\Unity\tools.doji.sentis-utils`.

## Package direction

- Follow Hugging Face diffusers: class names, defaults, and behavior match it unless Unity forces a difference. Write down such a difference in `internal-docs/`.
- Memory and speed features build on `tools.doji.sentis-utils`. Make Inference Engine-level changes there, not here.

## Measuring

- Follow the `model-perf-run` skill for any model load, benchmark, or RAM/VRAM measurement: the RAM watchdog, one Unity instance at a time, headless runs, nvidia-smi for VRAM.
- Run only one Unity instance at a time on this machine. Never run heavy work in the user's open Editor.
- Per-machine numbers go in the README performance table, with date, Unity version, graphics API and hardware.

## Changelog

Follow the `doji-changelog` skill. No figures measured on one machine in the changelog or in commit messages.

## Validation

- Preserve `.meta` files when you move or add Unity assets and scripts.
- Run the EditMode tests in the companion project after a change to a pipeline, a scheduler, or model loading. Test models come from AI Model Hub; a test that fails because a model is missing from the cache is not a regression.
