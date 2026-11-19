"""
Builds the tiny test pipelines of the Unity diffusers package and their reference data.

The tests compare the Unity pipelines with the official diffusers library on tiny, random-weight
pipelines. Each pipeline is made of the dummy components of an official diffusers fast test
(`get_dummy_components`, diffusers v0.43.0), exported to ONNX with optimum:

  sd    tests/pipelines/stable_diffusion/test_stable_diffusion.py        julienkay/tiny-stable-diffusion-1-pipe-onnx
  sd2   tests/pipelines/stable_diffusion_2/test_stable_diffusion.py      julienkay/tiny-stable-diffusion-2-pipe-onnx
  sdxl  tests/pipelines/stable_diffusion_xl/test_stable_diffusion_xl.py  julienkay/tiny-stable-diffusion-xl-pipe-onnx

Two kinds of reference data are written to Tests/Editor/Resources:
  * pipeline references come from the diffusers pipeline in torch (latents after each step, image slice,
    and the scheduler and prompt encoding of SDXL),
  * component references come from onnxruntime on the exact ONNX files Unity loads.

diffusers 0.43 and optimum-onnx need different versions of transformers and huggingface-hub, so this
script runs in two environments (see README.md):

  .venv         requirements.txt          save, upload, references
  .venv-export  requirements-export.txt   export

Usage:
  .venv/Scripts/python make_tiny_pipelines.py save <torch_root>
  .venv-export/Scripts/python make_tiny_pipelines.py export <torch_root> <onnx_root>
  .venv/Scripts/python make_tiny_pipelines.py upload <onnx_root>
  .venv/Scripts/python make_tiny_pipelines.py references [--onnx-root <onnx_root>]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESOURCES = os.path.normpath(os.path.join(HERE, "..", "..", "tools.doji.diffusers", "Tests", "Editor", "Resources"))

PROMPT = "A painting of a squirrel eating a burger"
NEGATIVE_PROMPT = "blurry"
DIFFUSERS_VERSION = "0.43.0"

# name: repo, revision, official test, guidance scale, expected image slice of that test.
# The revisions are the commits `upload` made; update them after each upload.
PIPELINES = {
    "sd": dict(
        repo="julienkay/tiny-stable-diffusion-1-pipe-onnx", revision="87731bfeaeaa067225e4d465cb8a43251f6bcd72",
        test="tests/pipelines/stable_diffusion/test_stable_diffusion.py, test_stable_diffusion_ddim",
        guidance=6.0, expected=[0.1641, 0.4640, 0.4864, 0.2683, 0.3652, 0.4507, 0.5290, 0.3307, 0.3977]),
    "sd2": dict(
        repo="julienkay/tiny-stable-diffusion-2-pipe-onnx", revision="a94652c9023b1732e78f5abcd2ce95266fef4f3e",
        test="tests/pipelines/stable_diffusion_2/test_stable_diffusion.py, test_stable_diffusion_ddim",
        guidance=6.0, expected=[0.5679, 0.6010, 0.5052, 0.5159, 0.5389, 0.4739, 0.5074, 0.4872, 0.4843]),
    "sdxl": dict(
        repo="julienkay/tiny-stable-diffusion-xl-pipe-onnx", revision="ceeef64525dc98ec1af2ee0247be16c9700d6f35",
        test="tests/pipelines/stable_diffusion_xl/test_stable_diffusion_xl.py, test_stable_diffusion_xl_euler",
        guidance=5.0, expected=[0.5556, 0.5318, 0.4649, 0.4321, 0.4824, 0.4624, 0.5183, 0.4981, 0.4692]),
}

STEPS = 2
# img2img: diffusers' default strength, and the step count of the img2img fast tests.
IMG2IMG_STRENGTH = 0.8
# guidance_rescale of the rescale_noise_cfg test run; 0.7 is the value its paper recommends.
GUIDANCE_RESCALE = 0.7


def save_values(name, values):
    values = np.asarray(values, dtype=np.float32).flatten()
    path = os.path.join(RESOURCES, name + ".txt")
    with open(path, "w", newline="\n") as f:
        f.write(",".join(format(float(v), ".9g") for v in values))
    print(f"  wrote {name} ({values.size} values)")


def image_slice(image_nchw):
    """The slice the official diffusers tests compare: last channel, bottom-right 3x3."""
    return np.asarray(image_nchw)[0, -1, -3:, -3:].flatten()


def report(name, actual, expected):
    diff = np.abs(np.asarray(actual) - np.asarray(expected)).max()
    print(f"  {name}: slice {np.round(actual, 5).tolist()}\n  official max diff {diff:.5f}")


# ---------------------------------------------------------------------------------------------
# Dummy pipelines: the get_dummy_components of the official tests, unchanged.
# ---------------------------------------------------------------------------------------------

def _clip_config(**kwargs):
    from transformers import CLIPTextConfig
    config = dict(bos_token_id=0, eos_token_id=2, layer_norm_eps=1e-05, pad_token_id=1, vocab_size=1000)
    config.update(kwargs)
    return CLIPTextConfig(**config)


def _ddim():
    from diffusers import DDIMScheduler
    return DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False)


def build_sd():
    import torch
    from diffusers import AutoencoderKL, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    cross_attention_dim = 8
    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(4, 8), layers_per_block=1, sample_size=32, time_cond_proj_dim=None, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=cross_attention_dim, norm_num_groups=2)
    scheduler = _ddim()
    torch.manual_seed(0)
    vae = AutoencoderKL(
        block_out_channels=[4, 8], in_channels=3, out_channels=3,
        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"], up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
        latent_channels=4, norm_num_groups=2)
    torch.manual_seed(0)
    text_encoder = CLIPTextModel(_clip_config(
        hidden_size=cross_attention_dim, intermediate_size=16, num_attention_heads=2, num_hidden_layers=2))
    tokenizer = CLIPTokenizer.from_pretrained("hf-internal-testing/tiny-random-clip")
    return StableDiffusionPipeline(
        unet=unet, scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        safety_checker=None, feature_extractor=None, image_encoder=None, requires_safety_checker=False)


def build_sd2():
    import torch
    from diffusers import AutoencoderKL, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=2, sample_size=32, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32, attention_head_dim=(2, 4), use_linear_projection=True)
    scheduler = _ddim()
    torch.manual_seed(0)
    vae = AutoencoderKL(
        block_out_channels=[32, 64], in_channels=3, out_channels=3,
        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"], up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
        latent_channels=4, sample_size=128)
    torch.manual_seed(0)
    text_encoder = CLIPTextModel(_clip_config(
        hidden_size=32, intermediate_size=37, num_attention_heads=4, num_hidden_layers=5, hidden_act="gelu", projection_dim=512))
    tokenizer = CLIPTokenizer.from_pretrained("hf-internal-testing/tiny-random-clip")
    return StableDiffusionPipeline(
        unet=unet, scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        safety_checker=None, feature_extractor=None, image_encoder=None, requires_safety_checker=False)


def build_sdxl():
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(2, 4), layers_per_block=2, time_cond_proj_dim=None, sample_size=32, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=(2, 4), use_linear_projection=True, addition_embed_type="text_time", addition_time_embed_dim=8,
        transformer_layers_per_block=(1, 2), projection_class_embeddings_input_dim=80, cross_attention_dim=64, norm_num_groups=1)
    scheduler = EulerDiscreteScheduler(
        beta_start=0.00085, beta_end=0.012, steps_offset=1, beta_schedule="scaled_linear", timestep_spacing="leading")
    torch.manual_seed(0)
    vae = AutoencoderKL(
        block_out_channels=[32, 64], in_channels=3, out_channels=3,
        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"], up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
        latent_channels=4, sample_size=128)
    torch.manual_seed(0)
    config = _clip_config(
        hidden_size=32, intermediate_size=37, num_attention_heads=4, num_hidden_layers=5, hidden_act="gelu", projection_dim=32)
    text_encoder = CLIPTextModel(config)
    tokenizer = CLIPTokenizer.from_pretrained("hf-internal-testing/tiny-random-clip")
    text_encoder_2 = CLIPTextModelWithProjection(config)
    tokenizer_2 = CLIPTokenizer.from_pretrained("hf-internal-testing/tiny-random-clip")
    return StableDiffusionXLPipeline(
        unet=unet, scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        text_encoder_2=text_encoder_2, tokenizer_2=tokenizer_2, image_encoder=None, feature_extractor=None)


BUILDERS = {"sd": build_sd, "sd2": build_sd2, "sdxl": build_sdxl}


def build(name):
    pipe = BUILDERS[name]()
    for component in pipe.components.values():
        if hasattr(component, "eval"):
            component.eval()
    pipe.set_progress_bar_config(disable=True)
    return pipe


# ---------------------------------------------------------------------------------------------
# save / export / upload
# ---------------------------------------------------------------------------------------------

README = """---
license: apache-2.0
library_name: diffusers
tags:
- onnx
- {tag}
- tiny-random
---
# {title} (ONNX)

Random weights, for tests only. The images it makes are noise.

The components are the dummy components of the official diffusers {version} test
`{test_file}` (`get_dummy_components`, seeded with `torch.manual_seed(0)`), exported to ONNX with optimum.

The regression tests of [tools.doji.diffusers](https://github.com/julienkay/com.doji.diffusers) use it.
`tools/tiny_pipelines/make_tiny_pipelines.py` in that repository makes it.
"""

TITLES = {
    "sd": ("Tiny random Stable Diffusion 1 pipeline", "stable-diffusion"),
    "sd2": ("Tiny random Stable Diffusion 2 pipeline", "stable-diffusion"),
    "sdxl": ("Tiny random Stable Diffusion XL pipeline", "stable-diffusion-xl"),
}


def save(torch_root):
    import shutil
    from huggingface_hub import snapshot_download

    # transformers 5 saves only tokenizer.json; the Unity tokenizer and the exporter read vocab.json and merges.txt.
    # The dummy pipelines load their tokenizers from this repo, so copy its files unchanged.
    tokenizer_files = ["vocab.json", "merges.txt", "special_tokens_map.json", "tokenizer_config.json"]
    clip = snapshot_download("hf-internal-testing/tiny-random-clip", allow_patterns=tokenizer_files)

    for name in PIPELINES:
        out = os.path.join(torch_root, name)
        build(name).save_pretrained(out)
        for tokenizer_dir in glob.glob(os.path.join(out, "tokenizer*")):
            shutil.rmtree(tokenizer_dir)
            os.makedirs(tokenizer_dir)
            for file in tokenizer_files:
                shutil.copy(os.path.join(clip, file), tokenizer_dir)
        for weights in glob.glob(os.path.join(out, "text_encoder*", "*.safetensors")):
            add_text_model_prefix(weights)
        print(f"saved {name} to {out}")


def add_text_model_prefix(path):
    """
    transformers 5 saves the CLIP text encoders without the `text_model.` prefix. transformers 4, which the
    exporter needs, then finds no weights and initializes the encoder at random, so write the prefix back.
    """
    from safetensors.torch import load_file, save_file

    tensors = load_file(path)
    renamed = {
        key if key.startswith(("text_model.", "text_projection.")) else f"text_model.{key}": value
        for key, value in tensors.items()
    }
    save_file(renamed, path, metadata={"format": "pt"})


def strip_local_paths(root):
    for path in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "_name_or_path" in data:
            del data["_name_or_path"]
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(data, f, indent=2)
                f.write("\n")


def export(torch_root, onnx_root):
    from optimum.exporters.onnx import main_export

    for name, info in PIPELINES.items():
        out = os.path.join(onnx_root, name)
        main_export(os.path.join(torch_root, name), output=out, task="text-to-image", opset=17)
        strip_local_paths(out)
        title, tag = TITLES[name]
        with open(os.path.join(out, "README.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(README.format(title=title, tag=tag, version=DIFFUSERS_VERSION, test_file=info["test"].split(",")[0]))
        print(f"exported {name} to {out}")


def upload(onnx_root):
    from huggingface_hub import HfApi

    api = HfApi()
    for name, info in PIPELINES.items():
        api.create_repo(info["repo"], exist_ok=True)
        commit = api.upload_folder(
            repo_id=info["repo"], folder_path=os.path.join(onnx_root, name),
            commit_message=f"Dummy components of the diffusers {DIFFUSERS_VERSION} fast test, exported with optimum")
        print(f"{name}: {info['repo']} @ {commit.oid}")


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


def img2img_image():
    """The input image of the official img2img fast tests: floats_tensor((1, 3, 32, 32), rng=random.Random(0)) / 2 + 0.5."""
    import random
    rng = random.Random(0)
    values = [rng.random() for _ in range(1 * 3 * 32 * 32)]
    return np.asarray(values, dtype=np.float32).reshape(1, 3, 32, 32) / 2 + 0.5


def check_export(what, onnx_value, torch_value, tolerance=1e-4):
    """The ONNX export must compute what the torch model of the reference pipeline computes."""
    diff = np.abs(np.asarray(onnx_value) - np.asarray(torch_value)).max()
    if diff > tolerance:
        raise RuntimeError(f"The ONNX {what} differs from the torch model by {diff}. Export the pipeline again.")


def write_components(prefix, root, pipe, latents, timestep):
    """Reference outputs of each ONNX component for the inputs the Unity tests feed."""
    import torch

    save_values(f"{prefix}_timestep", [timestep])
    ids = tokenize(pipe.tokenizer, PROMPT)
    save_values(f"{prefix}_input_ids", ids)

    te = ort_session(os.path.join(root, "text_encoder", "model.onnx"))
    te_out = te.run(None, ort_feed(te, {"input_ids": ids}))
    check_export("text encoder", te_out[0], pipe.text_encoder(torch.tensor(ids))[0])
    save_values(f"{prefix}_prompt_embeds", te_out[0])

    unet = ort_session(os.path.join(root, "unet", "model.onnx"))
    inputs = {"sample": latents, "timestep": np.array([timestep]), "encoder_hidden_states": te_out[0]}
    unet_out = unet.run(None, ort_feed(unet, inputs))[0]
    check_export("unet", unet_out, pipe.unet(torch.tensor(latents), timestep, encoder_hidden_states=torch.tensor(te_out[0])).sample, 1e-3)
    save_values(f"{prefix}_unet_output", unet_out)

    decoder = ort_session(os.path.join(root, "vae_decoder", "model.onnx"))
    save_values(f"{prefix}_vae_decoder_output", decoder.run(None, ort_feed(decoder, {"latent_sample": latents}))[0])

    # The Unity VaeEncoder returns the mean of the latent distribution: the first half of the channels.
    encoder = ort_session(os.path.join(root, "vae_encoder", "model.onnx"))
    image = img2img_image() * 2 - 1
    parameters = encoder.run(None, ort_feed(encoder, {"sample": image}))[0]
    save_values(f"{prefix}_img2img_image", img2img_image())
    save_values(f"{prefix}_vae_encoder_output", parameters[:, : parameters.shape[1] // 2])


def write_pipeline(name, pipe):
    import torch

    info = PIPELINES[name]
    prefix = f"tiny_{name}"
    shape = (1, pipe.unet.config.in_channels, pipe.unet.config.sample_size, pipe.unet.config.sample_size)
    latents = torch.randn(shape, generator=torch.Generator("cpu").manual_seed(0))
    save_values(f"{prefix}_latents", latents)

    steps = []

    def on_step_end(p, i, t, kwargs):
        steps.append(kwargs["latents"].numpy().copy())
        return kwargs

    image = pipe(PROMPT, latents=latents, num_inference_steps=STEPS, guidance_scale=info["guidance"], output_type="pt",
                 callback_on_step_end=on_step_end).images
    for i, step in enumerate(steps):
        save_values(f"{prefix}_step_{i}", step)
    save_values(f"{prefix}_image_slice", image_slice(image))
    report(name, image_slice(image), info["expected"])

    # The same run with rescale_noise_cfg.
    steps.clear()
    pipe(PROMPT, latents=latents, num_inference_steps=STEPS, guidance_scale=info["guidance"], output_type="pt",
         guidance_rescale=GUIDANCE_RESCALE, callback_on_step_end=on_step_end)
    for i, step in enumerate(steps):
        save_values(f"{prefix}_guidance_rescale_step_{i}", step)

    # The img2img timesteps for the default strength.
    pipe.scheduler.set_timesteps(STEPS)
    init_timestep = min(int(STEPS * IMG2IMG_STRENGTH), STEPS)
    t_start = max(STEPS - init_timestep, 0)
    save_values(f"{prefix}_img2img_timesteps", pipe.scheduler.timesteps[t_start * pipe.scheduler.order:])
    return latents.numpy()


def references_sd(name, root):
    print(name)
    pipe = build(name)
    latents = write_pipeline(name, pipe)
    pipe.scheduler.set_timesteps(STEPS)
    write_components(f"tiny_{name}", root, pipe, latents, int(pipe.scheduler.timesteps[0]))


def references_sdxl(root):
    import torch

    print("sdxl")
    pipe = build("sdxl")
    write_pipeline("sdxl", pipe)

    for folder, encoder, tokenizer in [("text_encoder", pipe.text_encoder, pipe.tokenizer), ("text_encoder_2", pipe.text_encoder_2, pipe.tokenizer_2)]:
        ids = tokenize(tokenizer, PROMPT)
        session = ort_session(os.path.join(root, folder, "model.onnx"))
        check_export(folder, session.run(None, ort_feed(session, {"input_ids": ids}))[0], encoder(torch.tensor(ids))[0])

    # Intermediate values, to tell a prompt encoding difference from a scheduler difference.
    prompt_embeds, negative, pooled, negative_pooled = pipe.encode_prompt(PROMPT, do_classifier_free_guidance=True)
    save_values("tiny_sdxl_prompt_embeds", prompt_embeds)
    save_values("tiny_sdxl_pooled_prompt_embeds", pooled)
    _, negative, _, negative_pooled = pipe.encode_prompt(PROMPT, do_classifier_free_guidance=True, negative_prompt=NEGATIVE_PROMPT)
    save_values("tiny_sdxl_negative_prompt_embeds", negative)
    save_values("tiny_sdxl_negative_pooled_prompt_embeds", negative_pooled)
    pipe.scheduler.set_timesteps(STEPS)
    save_values("tiny_sdxl_timesteps", pipe.scheduler.timesteps)
    save_values("tiny_sdxl_sigmas", pipe.scheduler.sigmas)
    save_values("tiny_sdxl_init_noise_sigma", [pipe.scheduler.init_noise_sigma])


def references(onnx_root):
    import torch
    from huggingface_hub import snapshot_download

    torch.set_grad_enabled(False)

    def root_of(name):
        if onnx_root:
            return os.path.join(onnx_root, name)
        return snapshot_download(PIPELINES[name]["repo"], revision=PIPELINES[name]["revision"])

    references_sd("sd", root_of("sd"))
    references_sd("sd2", root_of("sd2"))
    references_sdxl(root_of("sdxl"))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("save")
    s.add_argument("torch_root")
    e = sub.add_parser("export")
    e.add_argument("torch_root")
    e.add_argument("onnx_root")
    u = sub.add_parser("upload")
    u.add_argument("onnx_root")
    r = sub.add_parser("references")
    r.add_argument("--onnx-root", help="local ONNX exports; downloads the pinned repos when omitted")
    args = parser.parse_args()

    if args.command == "save":
        save(args.torch_root)
    elif args.command == "export":
        export(args.torch_root, args.onnx_root)
    elif args.command == "upload":
        upload(args.onnx_root)
    else:
        references(args.onnx_root)


if __name__ == "__main__":
    sys.exit(main())
