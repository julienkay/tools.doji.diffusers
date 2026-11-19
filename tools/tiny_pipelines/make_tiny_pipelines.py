"""
Builds the tiny test pipelines of the Unity diffusers package and their reference data.

The tests compare the Unity pipelines against the official diffusers library on tiny,
random-weight pipelines. Each pipeline is the same one the official diffusers tests use:

  sd    hf-internal-testing/tiny-random-OnnxStableDiffusionPipeline (official ONNX repo,
        used by diffusers' OnnxStableDiffusionPipelineFastTests)
  sd2   the dummy components of diffusers' StableDiffusion2PipelineFastTests,
        exported to ONNX with optimum (`export-sd2`, uploaded to julienkay/tiny-stable-diffusion-2-pipe-onnx)
  sdxl  hf-internal-testing/tiny-stable-diffusion-xl-pipe (official repo with ONNX exports)

Two kinds of reference data are written to Tests/Editor/Resources:
  * pipeline references come from the diffusers library (latents after each step, image slice),
  * component references come from onnxruntime on the exact ONNX files Unity loads.

Usage:
  python make_tiny_pipelines.py export-sd2 <out_dir>
  python make_tiny_pipelines.py references [--sd2 <local sd2 onnx dir>]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RESOURCES = os.path.normpath(os.path.join(HERE, "..", "..", "tools.doji.diffusers", "Tests", "Editor", "Resources"))

PROMPT = "A painting of a squirrel eating a burger"

SD_REPO, SD_REVISION = "hf-internal-testing/tiny-random-OnnxStableDiffusionPipeline", "a42f662ec86a14033aa8894b954225fa07905134"
SDXL_REPO, SDXL_REVISION = "hf-internal-testing/tiny-stable-diffusion-xl-pipe", "fa06b5c3d6d45fabd978486616c6dae068519e85"
SD2_REPO = "julienkay/tiny-stable-diffusion-2-pipe-onnx"

# Expected image slices of the official diffusers tests.
SD_EXPECTED = [0.65072, 0.58492, 0.48219, 0.55521, 0.53180, 0.55939, 0.50697, 0.39800, 0.46455]  # test_onnx_stable_diffusion.py, test_pipeline_default_ddim
SD2_EXPECTED = [0.5679, 0.6010, 0.5052, 0.5159, 0.5389, 0.4739, 0.5074, 0.4872, 0.4843]  # stable_diffusion_2/test_stable_diffusion.py, test_stable_diffusion_ddim


def save(name, values):
    values = np.asarray(values, dtype=np.float32).flatten()
    path = os.path.join(RESOURCES, name + ".txt")
    with open(path, "w", newline="\n") as f:
        f.write(",".join(format(float(v), ".9g") for v in values))
    print(f"  wrote {name} ({values.size} values)")


def image_slice(image_nhwc):
    """The slice the official diffusers tests compare: last channel, bottom-right 3x3."""
    return np.asarray(image_nhwc)[0, -3:, -3:, -1].flatten()


def report(name, actual, expected):
    diff = np.abs(np.asarray(actual) - np.asarray(expected)).max()
    print(f"  {name}: slice {np.round(actual, 5).tolist()}\n  official max diff {diff:.5f}")


# ---------------------------------------------------------------------------------------------
# SD2: rebuild the dummy components of the official diffusers test and export them to ONNX.
# ---------------------------------------------------------------------------------------------

def build_sd2_pipeline():
    """Same as StableDiffusion2PipelineTesterConfig.get_dummy_components in diffusers."""
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=2, sample_size=32, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32, attention_head_dim=(2, 4), use_linear_projection=True)
    scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False)
    torch.manual_seed(0)
    vae = AutoencoderKL(
        block_out_channels=[32, 64], in_channels=3, out_channels=3,
        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"], up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
        latent_channels=4, sample_size=128)
    torch.manual_seed(0)
    text_encoder = CLIPTextModel(CLIPTextConfig(
        bos_token_id=0, eos_token_id=2, hidden_size=32, intermediate_size=37, layer_norm_eps=1e-05, num_attention_heads=4,
        num_hidden_layers=5, pad_token_id=1, vocab_size=1000, hidden_act="gelu", projection_dim=512))
    tokenizer = CLIPTokenizer.from_pretrained("hf-internal-testing/tiny-random-clip")
    pipe = StableDiffusionPipeline(
        unet=unet, scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        safety_checker=None, feature_extractor=None, image_encoder=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    return pipe


SD2_README = """---
license: apache-2.0
library_name: diffusers
tags:
- onnx
- stable-diffusion
- tiny-random
---
# Tiny random Stable Diffusion 2 pipeline (ONNX)

Random weights, for tests only. The images it makes are noise.

The components are the dummy components of the official diffusers test
`tests/pipelines/stable_diffusion_2/test_stable_diffusion.py` (`get_dummy_components`, seeded with
`torch.manual_seed(0)`), exported to ONNX with optimum. It has the Stable Diffusion 2 specifics of
that test: a UNet with linear projections and a GELU CLIP text encoder.

The regression tests of [tools.doji.diffusers](https://github.com/julienkay/com.doji.diffusers) use it.
`tools/tiny_pipelines/make_tiny_pipelines.py` in that repository makes it.
"""


def strip_local_paths(root):
    for path in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "_name_or_path" in data:
            del data["_name_or_path"]
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(data, f, indent=2)
                f.write("\n")


def export_sd2(out_dir):
    import shutil
    import tempfile
    from optimum.exporters.onnx import main_export

    pipe = build_sd2_pipeline()
    image = pipe(PROMPT, generator=torch.Generator("cpu").manual_seed(0), num_inference_steps=2, guidance_scale=6.0, output_type="np").images
    report("sd2 (torch)", image_slice(image), SD2_EXPECTED)

    # The exporter keeps the safetensors files open on Windows, so cleanup may fail.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as torch_dir:
        pipe.save_pretrained(torch_dir)
        main_export(torch_dir, output=out_dir, task="text-to-image", opset=17)
    strip_local_paths(out_dir)
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(SD2_README)
    print(f"exported to {out_dir}")


# ---------------------------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------------------------

def ort_session(path):
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def ort_feed(session, values):
    """Casts each input to the dtype and rank the model declares."""
    types = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(int32)": np.int32}
    feed = {}
    for i in session.get_inputs():
        v = np.asarray(values[i.name]).astype(types[i.type])
        if len(i.shape) == 0:
            v = v.reshape(())
        feed[i.name] = v
    return feed


def tokenize(tokenizer, text):
    return tokenizer(text, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="np").input_ids


def write_components(prefix, root, tokenizer, latents, timestep, text_encoder_dir="text_encoder", extra_unet_inputs=None):
    """Reference outputs of each ONNX component for the inputs the Unity tests feed."""
    save(f"{prefix}_timestep", [timestep])
    ids = tokenize(tokenizer, PROMPT)
    save(f"{prefix}_input_ids", ids)

    te = ort_session(os.path.join(root, text_encoder_dir, "model.onnx"))
    te_out = te.run(None, ort_feed(te, {"input_ids": ids}))
    save(f"{prefix}_prompt_embeds", te_out[0])

    unet = ort_session(os.path.join(root, "unet", "model.onnx"))
    inputs = {"sample": latents, "timestep": np.array([timestep]), "encoder_hidden_states": te_out[0]}
    inputs.update(extra_unet_inputs or {})
    save(f"{prefix}_unet_output", unet.run(None, ort_feed(unet, inputs))[0])

    decoder = ort_session(os.path.join(root, "vae_decoder", "model.onnx"))
    save(f"{prefix}_vae_decoder_output", decoder.run(None, ort_feed(decoder, {"latent_sample": latents}))[0])
    return te_out


def references_sd():
    """Official ONNX tiny pipeline, run through diffusers' OnnxStableDiffusionPipeline."""
    from diffusers import OnnxStableDiffusionPipeline
    from huggingface_hub import snapshot_download

    print("sd")
    root = snapshot_download(SD_REPO, revision=SD_REVISION)
    pipe = OnnxStableDiffusionPipeline.from_pretrained(root)
    pipe.set_progress_bar_config(disable=True)

    # OnnxStableDiffusionPipelineFastTests: 512x512 (the tiny VAE decodes to 128x128), 2 steps, cfg 7.5, RandomState(0).
    latents = np.random.RandomState(0).randn(1, 4, 64, 64).astype(np.float32)
    save("tiny_sd_latents", latents)
    steps = []
    image = pipe(PROMPT, latents=latents, num_inference_steps=2, guidance_scale=7.5, output_type="np",
                 callback=lambda i, t, l: steps.append(np.array(l))).images
    for i, step in enumerate(steps):
        save(f"tiny_sd_step_{i}", step)
    save("tiny_sd_image_slice", image_slice(image))
    report("sd", image_slice(image), SD_EXPECTED)

    pipe.scheduler.set_timesteps(2)
    write_components("tiny_sd", root, pipe.tokenizer, latents, int(pipe.scheduler.timesteps[0]))


def references_sd2(sd2_root):
    """SD2 dummy pipeline run through diffusers' StableDiffusionPipeline in torch."""
    print("sd2")
    pipe = build_sd2_pipeline()
    latents = torch.randn((1, 4, 32, 32), generator=torch.Generator("cpu").manual_seed(0))
    save("tiny_sd2_latents", latents)

    steps = []
    def on_step_end(p, i, t, kwargs):
        steps.append(kwargs["latents"].numpy().copy())
        return kwargs
    image = pipe(PROMPT, latents=latents, num_inference_steps=2, guidance_scale=6.0, output_type="np", callback_on_step_end=on_step_end).images
    for i, step in enumerate(steps):
        save(f"tiny_sd2_step_{i}", step)
    save("tiny_sd2_image_slice", image_slice(image))
    report("sd2", image_slice(image), SD2_EXPECTED)

    pipe.scheduler.set_timesteps(2)
    write_components("tiny_sd2", sd2_root, pipe.tokenizer, latents.numpy(), int(pipe.scheduler.timesteps[0]))


def references_sdxl():
    """Official tiny SDXL pipeline: diffusers' StableDiffusionXLPipeline on its torch weights."""
    from diffusers import StableDiffusionXLPipeline
    from huggingface_hub import snapshot_download

    print("sdxl")
    root = snapshot_download(SDXL_REPO, revision=SDXL_REVISION, allow_patterns=["*.json", "*.txt", "*/model.onnx", "*.bin"])
    pipe = StableDiffusionXLPipeline.from_pretrained(root, use_safetensors=False)
    pipe.set_progress_bar_config(disable=True)

    latents = torch.randn((1, 4, 32, 32), generator=torch.Generator("cpu").manual_seed(0))
    save("tiny_sdxl_latents", latents)
    steps = []
    def on_step_end(p, i, t, kwargs):
        steps.append(kwargs["latents"].numpy().copy())
        return kwargs
    image = pipe(PROMPT, latents=latents, num_inference_steps=2, guidance_scale=5.0, output_type="np", callback_on_step_end=on_step_end).images
    for i, step in enumerate(steps):
        save(f"tiny_sdxl_step_{i}", step)
    save("tiny_sdxl_image_slice", image_slice(image))
    print(f"  sdxl: slice {np.round(image_slice(image), 5).tolist()}")

    # Intermediate values, to tell a prompt encoding difference from a scheduler difference.
    prompt_embeds, _, pooled, _ = pipe.encode_prompt(PROMPT, do_classifier_free_guidance=True)
    save("tiny_sdxl_prompt_embeds", prompt_embeds)
    save("tiny_sdxl_pooled_prompt_embeds", pooled)
    pipe.scheduler.set_timesteps(2)
    save("tiny_sdxl_timesteps", pipe.scheduler.timesteps)
    save("tiny_sdxl_sigmas", pipe.scheduler.sigmas)
    save("tiny_sdxl_init_noise_sigma", [pipe.scheduler.init_noise_sigma])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export-sd2")
    e.add_argument("out_dir")
    r = sub.add_parser("references")
    r.add_argument("--sd2", help="local SD2 ONNX export; downloads the pinned repo when omitted")
    r.add_argument("--sd2-revision", default="main")
    args = parser.parse_args()

    if args.command == "export-sd2":
        export_sd2(args.out_dir)
        return

    torch.set_grad_enabled(False)
    references_sd()
    sd2_root = args.sd2
    if sd2_root is None:
        from huggingface_hub import snapshot_download
        sd2_root = snapshot_download(SD2_REPO, revision=args.sd2_revision)
    references_sd2(sd2_root)
    references_sdxl()


if __name__ == "__main__":
    sys.exit(main())
