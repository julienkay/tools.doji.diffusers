"""
Builds the tiny test pipelines in diffusers' own format (.safetensors) and their reference data.

The Unity package loads these pipelines from their .safetensors files and builds each model in C#. Each pipeline is
made of the dummy components of an official diffusers fast test (`get_dummy_components`, diffusers v0.43.0):

  marigold          tests/pipelines/marigold/test_marigold_depth.py      julienkay/tiny-marigold-depth-pipe
  sdxl_controlnet   tests/pipelines/controlnet/test_controlnet_sdxl.py   julienkay/tiny-stable-diffusion-xl-controlnet-pipe

The ControlNet of the test starts with its zero convolutions at zero, so its output would not change the image.
This script gives them random values, seeded, so the tests see the ControlNet.

Runs in the reference environment (.venv, see README.md):

  .venv/Scripts/python make_tiny_safetensors.py save <root>
  .venv/Scripts/python make_tiny_safetensors.py references <root>
  .venv/Scripts/python make_tiny_safetensors.py upload <root>
"""
import argparse
import os
import sys

import numpy as np

from make_tiny_pipelines import DIFFUSERS_VERSION, PROMPT, add_text_model_prefix, image_slice, report, save_values, strip_local_paths

REPOS = {
    "marigold": dict(repo="julienkay/tiny-marigold-depth-pipe", revision=None,
                     test="tests/pipelines/marigold/test_marigold_depth.py",
                     title="Tiny random Marigold depth pipeline", tag="marigold"),
    "sdxl_controlnet": dict(repo="julienkay/tiny-stable-diffusion-xl-controlnet-pipe", revision=None,
                            test="tests/pipelines/controlnet/test_controlnet_sdxl.py",
                            title="Tiny random Stable Diffusion XL ControlNet pipeline", tag="controlnet"),
}
# The ControlNet of sdxl_controlnet, saved as its own model.
CONTROLNET_REPO = "julienkay/tiny-controlnet-sdxl"

# The official expected slices of the Marigold dummy tests: (kwargs, expected slice).
MARIGOLD_OFFICIAL = [
    (dict(num_inference_steps=1, processing_resolution=32, ensemble_size=1, batch_size=1, match_input_resolution=True),
     [0.43236, 0.51501, 0.48238, 0.44006, 0.43599, 0.41085, 0.52954, 0.48522, 0.45657]),
    (dict(num_inference_steps=1, processing_resolution=16, ensemble_size=1, batch_size=1, match_input_resolution=True),
     [0.44456, 0.46029, 0.46816, 0.49435, 0.49284, 0.49209, 0.51925, 0.50912, 0.50405]),
    (dict(num_inference_steps=1, processing_resolution=32, ensemble_size=3, ensembling_kwargs={"reduction": "mean"},
          batch_size=1, match_input_resolution=True),
     [0.40174, 0.46115, 0.36546, 0.39683, 0.38719, 0.33537, 0.52263, 0.45821, 0.41951]),
]

# The Marigold cases the Unity tests run: name, input size (h, w), pipeline kwargs.
MARIGOLD_CASES = [
    ("native", (32, 32), dict(processing_resolution=0)),
    ("p16", (32, 32), dict(processing_resolution=16)),
    ("p16_bicubic", (32, 32), dict(processing_resolution=16, resample_method_input="bicubic", resample_method_output="nearest-exact")),
    ("p16_unmatched", (32, 32), dict(processing_resolution=16, match_input_resolution=False)),
    ("padded", (32, 21), dict(processing_resolution=0)),
    ("e3_mean", (32, 32), dict(processing_resolution=0, ensemble_size=3, ensembling_kwargs={"reduction": "mean"})),
    ("e4_median_b2", (32, 32), dict(processing_resolution=0, ensemble_size=4, batch_size=2, output_uncertainty=True)),
]

CONTROLNET_GUIDANCE = 6.0
CONTROLNET_STEPS = 2
# The ControlNet cases the Unity tests run: name, pipeline kwargs.
CONTROLNET_CASES = [
    ("default", dict()),
    ("guess", dict(guess_mode=True)),
    ("scale", dict(controlnet_conditioning_scale=0.5, control_guidance_end=0.5)),
]


def generator(seed):
    import torch
    return torch.Generator("cpu").manual_seed(seed)


def clip_tokenizer():
    from transformers import CLIPTokenizer
    return CLIPTokenizer.from_pretrained("hf-internal-testing/tiny-random-clip")


def build_marigold():
    import torch
    from diffusers import AutoencoderKL, LCMScheduler, MarigoldDepthPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=2, time_cond_proj_dim=None, sample_size=32, in_channels=8, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32)
    scheduler = LCMScheduler(
        beta_start=0.00085, beta_end=0.012, prediction_type="v_prediction", set_alpha_to_one=False, steps_offset=1,
        beta_schedule="scaled_linear", clip_sample=False, thresholding=False)
    torch.manual_seed(0)
    vae = AutoencoderKL(
        block_out_channels=[32, 64], in_channels=3, out_channels=3,
        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"], up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
        latent_channels=4)
    torch.manual_seed(0)
    text_encoder = CLIPTextModel(CLIPTextConfig(
        bos_token_id=0, eos_token_id=2, hidden_size=32, intermediate_size=37, layer_norm_eps=1e-05, num_attention_heads=4,
        num_hidden_layers=5, pad_token_id=1, vocab_size=1000))
    return MarigoldDepthPipeline(
        unet=unet, scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=clip_tokenizer(),
        prediction_type="depth", scale_invariant=True, shift_invariant=True)


def build_sdxl_controlnet(randomize=True):
    import torch
    from diffusers import AutoencoderKL, ControlNetModel, EulerDiscreteScheduler, StableDiffusionXLControlNetPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=2, sample_size=32, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=(2, 4), use_linear_projection=True, addition_embed_type="text_time", addition_time_embed_dim=8,
        transformer_layers_per_block=(1, 2), projection_class_embeddings_input_dim=80, cross_attention_dim=64, time_cond_proj_dim=None)
    torch.manual_seed(0)
    controlnet = ControlNetModel(
        block_out_channels=(32, 64), layers_per_block=2, in_channels=4, down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        conditioning_embedding_out_channels=(16, 32), attention_head_dim=(2, 4), use_linear_projection=True,
        addition_embed_type="text_time", addition_time_embed_dim=8, transformer_layers_per_block=(1, 2),
        projection_class_embeddings_input_dim=80, cross_attention_dim=64)
    torch.manual_seed(0)
    scheduler = EulerDiscreteScheduler(
        beta_start=0.00085, beta_end=0.012, steps_offset=1, beta_schedule="scaled_linear", timestep_spacing="leading")
    torch.manual_seed(0)
    vae = AutoencoderKL(
        block_out_channels=[32, 64], in_channels=3, out_channels=3,
        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"], up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
        latent_channels=4)
    torch.manual_seed(0)
    config = CLIPTextConfig(
        bos_token_id=0, eos_token_id=2, hidden_size=32, intermediate_size=37, layer_norm_eps=1e-05, num_attention_heads=4,
        num_hidden_layers=5, pad_token_id=1, vocab_size=1000, hidden_act="gelu", projection_dim=32)
    text_encoder = CLIPTextModel(config)
    text_encoder_2 = CLIPTextModelWithProjection(config)
    if randomize:
        # The zero convolutions, seeded, so the ControlNet changes the image.
        torch.manual_seed(1)
        with torch.no_grad():
            zero = [controlnet.controlnet_cond_embedding.conv_out, controlnet.controlnet_mid_block, *controlnet.controlnet_down_blocks]
            for module in zero:
                for p in module.parameters():
                    p.normal_(0.0, 0.2)
    return StableDiffusionXLControlNetPipeline(
        unet=unet, controlnet=controlnet, scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=clip_tokenizer(),
        text_encoder_2=text_encoder_2, tokenizer_2=clip_tokenizer(), feature_extractor=None, image_encoder=None)


BUILDERS = {"marigold": build_marigold, "sdxl_controlnet": build_sdxl_controlnet}


def build(name, **kwargs):
    pipe = BUILDERS[name](**kwargs)
    for component in pipe.components.values():
        if hasattr(component, "eval"):
            component.eval()
    pipe.set_progress_bar_config(disable=True)
    return pipe


README = """---
license: apache-2.0
library_name: diffusers
tags:
- {tag}
- tiny-random
---
# {title}

Random weights, for tests only. Its outputs are noise.

The components are the dummy components of the official diffusers {version} test
`{test_file}` (`get_dummy_components`, seeded with `torch.manual_seed(0)`), saved with `save_pretrained`.{extra}

The regression tests of [tools.doji.diffusers](https://github.com/julienkay/com.doji.diffusers) use it.
`tools/tiny_pipelines/make_tiny_safetensors.py` in that repository makes it.
"""

EXTRA = {
    "marigold": "",
    "sdxl_controlnet": "\nThe zero convolutions of the ControlNet have random values (`torch.manual_seed(1)`, std 0.2) instead of zeros,\n"
                       "so that the ControlNet changes the image.",
}


def save(root):
    import glob
    import shutil
    from huggingface_hub import snapshot_download

    tokenizer_files = ["vocab.json", "merges.txt", "special_tokens_map.json", "tokenizer_config.json"]
    clip = snapshot_download("hf-internal-testing/tiny-random-clip", allow_patterns=tokenizer_files)
    for name, info in REPOS.items():
        out = os.path.join(root, name)
        pipe = build(name)
        if name == "sdxl_controlnet":
            # diffusers saves the ControlNet with the pipeline; it loads as its own model, from the repo root.
            controlnet = pipe.controlnet
            pipe.save_pretrained(out)
            shutil.rmtree(os.path.join(out, "controlnet"))
            controlnet.save_pretrained(os.path.join(root, "sdxl_controlnet_model"))
        else:
            pipe.save_pretrained(out)
        for tokenizer_dir in glob.glob(os.path.join(out, "tokenizer*")):
            shutil.rmtree(tokenizer_dir)
            os.makedirs(tokenizer_dir)
            for file in tokenizer_files:
                shutil.copy(os.path.join(clip, file), tokenizer_dir)
        for weights in glob.glob(os.path.join(out, "text_encoder*", "*.safetensors")):
            add_text_model_prefix(weights)
        strip_local_paths(out)
        with open(os.path.join(out, "README.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(README.format(title=info["title"], tag=info["tag"], version=DIFFUSERS_VERSION, test_file=info["test"], extra=EXTRA[name]))
        print(f"saved {name} to {out}")
    strip_local_paths(os.path.join(root, "sdxl_controlnet_model"))


def upload(root):
    from huggingface_hub import HfApi

    api = HfApi()
    for name, info in REPOS.items():
        api.create_repo(info["repo"], exist_ok=True)
        commit = api.upload_folder(repo_id=info["repo"], folder_path=os.path.join(root, name),
                                   commit_message=f"Dummy components of the diffusers {DIFFUSERS_VERSION} fast test")
        print(f"{name}: {info['repo']} @ {commit.oid}")
    api.create_repo(CONTROLNET_REPO, exist_ok=True)
    commit = api.upload_folder(repo_id=CONTROLNET_REPO, folder_path=os.path.join(root, "sdxl_controlnet_model"),
                               commit_message=f"ControlNet of the diffusers {DIFFUSERS_VERSION} fast test, random zero convolutions")
    print(f"sdxl_controlnet_model: {CONTROLNET_REPO} @ {commit.oid}")


# ---------------------------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------------------------

def load(name, root):
    """The saved pipeline, so the references come from the files Unity loads."""
    from diffusers import ControlNetModel, MarigoldDepthPipeline, StableDiffusionXLControlNetPipeline

    if name == "marigold":
        pipe = MarigoldDepthPipeline.from_pretrained(os.path.join(root, name))
    else:
        controlnet = ControlNetModel.from_pretrained(os.path.join(root, "sdxl_controlnet_model"))
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(os.path.join(root, name), controlnet=controlnet)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def ensemble_depth_float64():
    """diffusers' ensemble_depth with the alignment in float64, as the C# port computes it.

    diffusers aligns in float32: scipy's finite-difference steps (1.5e-8) are below float32 precision, so its gradients
    come from rounding. The C# port computes the same cost in double precision.
    """
    import inspect
    import textwrap
    import diffusers.pipelines.marigold.pipeline_marigold_depth as module

    source = textwrap.dedent(inspect.getsource(module.MarigoldDepthPipeline.ensemble_depth)).replace("@staticmethod\n", "")
    assert "depth.to(torch.float32)" in source
    namespace = dict(vars(module))
    exec(source.replace("depth.to(torch.float32)", "depth.to(torch.float64)"), namespace)

    def ensemble_depth(depth, *args, **kwargs):
        prediction, uncertainty = namespace["ensemble_depth"](depth.double(), *args, **kwargs)
        return prediction.float(), None if uncertainty is None else uncertainty.float()
    return ensemble_depth


def references_marigold(root):
    import torch

    print("marigold")
    official = build("marigold")
    for kwargs, expected in MARIGOLD_OFFICIAL:
        image = torch.randn((1, 3, 32, 32), generator=generator(0)).sigmoid()
        prediction = official(image, generator=generator(0), output_type="pt", **kwargs).prediction
        report(f"official {kwargs}", prediction[0, -1, -3:, -3:].flatten().numpy(), expected)

    pipe = load("marigold", root)
    pipe.ensemble_depth = ensemble_depth_float64()
    prefix = "tiny_marigold"
    empty = pipe.tokenizer("", padding="do_not_pad", max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids
    save_values(f"{prefix}_empty_text_embedding", pipe.text_encoder(empty)[0])
    for name, (h, w), kwargs in MARIGOLD_CASES:
        image = torch.randn((1, 3, h, w), generator=generator(0)).sigmoid()
        processed, _, _ = pipe.image_processor.preprocess(
            image, kwargs.get("processing_resolution"), kwargs.get("resample_method_input", "bilinear"))
        ensemble = kwargs.get("ensemble_size", 1)
        latent_shape = (ensemble, 4, processed.shape[2] // pipe.vae_scale_factor, processed.shape[3] // pipe.vae_scale_factor)
        latents = torch.randn(latent_shape, generator=generator(1))
        out = pipe(image, num_inference_steps=1, latents=latents, output_type="pt", **kwargs)
        save_values(f"{prefix}_{name}_image", image)
        save_values(f"{prefix}_{name}_preprocessed", processed)
        save_values(f"{prefix}_{name}_latents", latents)
        save_values(f"{prefix}_{name}_prediction", out.prediction)
        save_values(f"{prefix}_{name}_prediction_shape", out.prediction.shape)
        if out.uncertainty is not None:
            save_values(f"{prefix}_{name}_uncertainty", out.uncertainty)
        print(f"  {name}: prediction {tuple(out.prediction.shape)}")

    # The VAE encoder, the timestep and the UNet of the native case.
    image = torch.randn((1, 3, 32, 32), generator=generator(0)).sigmoid()
    image_latent = pipe.vae.encode(image * 2 - 1).latent_dist.mode()
    save_values(f"{prefix}_vae_encoder_output", image_latent)
    pipe.scheduler.set_timesteps(1)
    t = pipe.scheduler.timesteps[0]
    latents = torch.randn((1, 4, 16, 16), generator=generator(1))
    sample = torch.cat([image_latent * pipe.vae.config.scaling_factor, latents], dim=1)
    noise = pipe.unet(sample, t, encoder_hidden_states=pipe.text_encoder(empty)[0], return_dict=False)[0]
    save_values(f"{prefix}_timestep", [float(t)])
    save_values(f"{prefix}_unet_output", noise)
    save_values(f"{prefix}_step_output", pipe.scheduler.step(noise, t, latents).prev_sample)


def references_controlnet(root):
    import torch
    from diffusers.utils.torch_utils import randn_tensor

    print("sdxl_controlnet")
    pipe = load("sdxl_controlnet", root)
    prefix = "tiny_sdxl_controlnet"
    image = randn_tensor((1, 3, 64, 64), generator=generator(0))
    latents = torch.randn((1, 4, 32, 32), generator=generator(1))
    save_values(f"{prefix}_image", image)
    save_values(f"{prefix}_latents", latents)

    for name, kwargs in CONTROLNET_CASES:
        steps = []

        def on_step_end(p, i, t, kw):
            steps.append(kw["latents"].numpy().copy())
            return kw

        out = pipe(PROMPT, image=image, latents=latents, num_inference_steps=CONTROLNET_STEPS, guidance_scale=CONTROLNET_GUIDANCE,
                   output_type="pt", callback_on_step_end=on_step_end, **kwargs).images
        for i, step in enumerate(steps):
            save_values(f"{prefix}_{name}_step_{i}", step)
        save_values(f"{prefix}_{name}_image_slice", image_slice(out))
        print(f"  {name}: slice {np.round(image_slice(out), 5).tolist()}")

    # The ControlNet alone, on the inputs of the first step of the default case without guidance.
    prompt_embeds, _, pooled, _ = pipe.encode_prompt(PROMPT, do_classifier_free_guidance=False)
    pipe.scheduler.set_timesteps(CONTROLNET_STEPS)
    t = pipe.scheduler.timesteps[0]
    sample = pipe.scheduler.scale_model_input(latents * pipe.scheduler.init_noise_sigma, t)
    time_ids = torch.tensor([[64.0, 64.0, 0.0, 0.0, 64.0, 64.0]])
    down, mid = pipe.controlnet(sample, t, encoder_hidden_states=prompt_embeds, controlnet_cond=image, return_dict=False,
                                added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids})
    save_values(f"{prefix}_controlnet_timestep", [float(t)])
    save_values(f"{prefix}_controlnet_sample", sample)
    save_values(f"{prefix}_controlnet_prompt_embeds", prompt_embeds)
    save_values(f"{prefix}_controlnet_pooled_prompt_embeds", pooled)
    for i, d in enumerate(down):
        save_values(f"{prefix}_controlnet_down_{i}", d)
    save_values(f"{prefix}_controlnet_mid", mid)


def references(root):
    import torch
    torch.set_grad_enabled(False)
    references_marigold(root)
    references_controlnet(root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["save", "references", "upload"])
    parser.add_argument("root")
    args = parser.parse_args()
    {"save": save, "references": references, "upload": upload}[args.command](args.root)


if __name__ == "__main__":
    sys.exit(main())
