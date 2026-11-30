"""
Writes the tiny SDXL test pipeline of make_tiny_pipelines.py as one .safetensors file in the layout of the original
Stability AI checkpoints (model.diffusion_model.*, conditioner.embedders.0/1.*, first_stage_model.*), as
RunDiffusion/Juggernaut-XI-v11 and other single-file SDXL models have it, next to the diffusers configs and
tokenizers of the pipeline.

The weights are those of julienkay/tiny-stable-diffusion-xl-pipe-onnx, so the Unity tests compare
StableDiffusionXLPipeline.FromSingleFile with the existing tiny_sdxl_* reference data. Before it writes anything, the
script checks that diffusers' own StableDiffusionXLPipeline.from_single_file reads the file back to the same weights.

Usage:
  .venv/Scripts/python make_tiny_sdxl_single_file.py write <out>
  .venv/Scripts/python make_tiny_sdxl_single_file.py upload <out>
"""
import glob
import os
import shutil
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiny_pipelines as tiny  # noqa: E402

REPO = "julienkay/tiny-stable-diffusion-xl-pipe-single-file"
FILE = "tiny-sdxl.safetensors"

RESNET = [("norm1", "in_layers.0"), ("conv1", "in_layers.2"), ("norm2", "out_layers.0"), ("conv2", "out_layers.3"),
          ("time_emb_proj", "emb_layers.1"), ("conv_shortcut", "skip_connection")]


def unet_to_ldm(state, layers):
    """The inverse of diffusers' convert_ldm_unet_checkpoint."""
    fixed = {"time_embedding.linear_1": "time_embed.0", "time_embedding.linear_2": "time_embed.2",
             "add_embedding.linear_1": "label_emb.0.0", "add_embedding.linear_2": "label_emb.0.2",
             "conv_in": "input_blocks.0.0", "conv_norm_out": "out.0", "conv_out": "out.2"}
    up_has_attention = {int(k.split(".")[1]) for k in state if k.startswith("up_blocks.") and ".attentions." in k}
    out = {}
    for key, value in state.items():
        p = key.split(".")
        head, rest = ".".join(p[:-1]), p[-1]
        if head in fixed:
            out[f"{fixed[head]}.{rest}"] = value
            continue
        if p[0] in ("down_blocks", "up_blocks"):
            b, kind = int(p[1]), p[2]
            if kind == "downsamplers":
                new = f"input_blocks.{(b + 1) * (layers + 1)}.0.op." + ".".join(p[5:])
            elif kind == "upsamplers":
                index = b * (layers + 1) + layers
                new = f"output_blocks.{index}.{2 if b in up_has_attention else 1}.conv." + ".".join(p[5:])
            else:
                l = int(p[3])
                index = 1 + b * (layers + 1) + l if p[0] == "down_blocks" else b * (layers + 1) + l
                prefix = "input_blocks" if p[0] == "down_blocks" else "output_blocks"
                inner = ".".join(p[4:])
                if kind == "resnets":
                    for d, ldm in RESNET:
                        inner = inner.replace(d, ldm)
                new = f"{prefix}.{index}.{0 if kind == 'resnets' else 1}.{inner}"
        elif p[0] == "mid_block":
            kind, i, inner = p[1], int(p[2]), ".".join(p[3:])
            if kind == "resnets":
                for d, ldm in RESNET:
                    inner = inner.replace(d, ldm)
                new = f"middle_block.{0 if i == 0 else 2}.{inner}"
            else:
                new = f"middle_block.1.{inner}"
        else:
            raise KeyError(key)
        out[new] = value
    return {"model.diffusion_model." + k: v for k, v in out.items()}


def vae_to_ldm(state, up_blocks):
    """The inverse of diffusers' convert_ldm_vae_checkpoint. Attention weights become 1x1 convolutions, as in the
    original checkpoints."""
    out = {}
    for key, value in state.items():
        new = key.replace("conv_norm_out", "norm_out").replace("conv_shortcut", "nin_shortcut")
        p = new.split(".")
        if p[1] == "down_blocks":
            new = new.replace(f"down_blocks.{p[2]}.resnets", f"down.{p[2]}.block") \
                     .replace(f"down_blocks.{p[2]}.downsamplers.0", f"down.{p[2]}.downsample")
        elif p[1] == "up_blocks":
            i = int(p[2])
            new = new.replace(f"up_blocks.{i}.resnets", f"up.{up_blocks - 1 - i}.block") \
                     .replace(f"up_blocks.{i}.upsamplers.0", f"up.{up_blocks - 1 - i}.upsample")
        elif p[1] == "mid_block":
            new = new.replace("mid_block.resnets.0", "mid.block_1").replace("mid_block.resnets.1", "mid.block_2")
            if ".attentions.0." in new:
                new = new.replace("mid_block.attentions.0", "mid.attn_1").replace("group_norm", "norm") \
                         .replace("to_q", "q").replace("to_k", "k").replace("to_v", "v").replace("to_out.0", "proj_out")
                if value.dim() == 2:
                    value = value[:, :, None, None]
        out["first_stage_model." + new] = value
    return out


def text_model(state):
    return {k if k.startswith(("text_model.", "text_projection.")) else f"text_model.{k}": v for k, v in state.items()}


def clip_to_ldm(state):
    return {"conditioner.embedders.0.transformer." + k: v for k, v in text_model(state).items()}


def open_clip_to_ldm(state):
    """The inverse of diffusers' convert_open_clip_checkpoint: fused in_proj, text_projection as x @ P."""
    prefix = "conditioner.embedders.1.model."
    state = text_model(state)
    out = {}
    fixed = {"text_model.embeddings.position_embedding.weight": "positional_embedding",
             "text_model.embeddings.token_embedding.weight": "token_embedding.weight",
             "text_model.final_layer_norm.weight": "ln_final.weight",
             "text_model.final_layer_norm.bias": "ln_final.bias"}
    for key, value in state.items():
        if key in fixed:
            out[prefix + fixed[key]] = value
        elif key == "text_projection.weight":
            out[prefix + "text_projection"] = value.T.contiguous()
        elif key.startswith("text_model.encoder.layers."):
            new = key.replace("text_model.encoder.layers.", "transformer.resblocks.").replace("layer_norm1", "ln_1") \
                     .replace("layer_norm2", "ln_2").replace(".fc1.", ".c_fc.").replace(".fc2.", ".c_proj.") \
                     .replace(".self_attn", ".attn")
            if any(f".attn.{x}_proj." in new for x in "qkv"):
                continue
            out[prefix + new] = value
    layers = {int(k.split(".")[3]) for k in state if k.startswith("text_model.encoder.layers.")}
    for i in layers:
        a = f"text_model.encoder.layers.{i}.self_attn."
        for part in ("weight", "bias"):
            out[f"{prefix}transformer.resblocks.{i}.attn.in_proj_{part}"] = torch.cat(
                [state[f"{a}{x}_proj.{part}"] for x in "qkv"]).contiguous()
    return out


def write(out):
    from diffusers import StableDiffusionXLPipeline
    from safetensors.torch import save_file

    pipe = tiny.build("sdxl")
    tensors = {}
    tensors.update(unet_to_ldm(pipe.unet.state_dict(), pipe.unet.config.layers_per_block))
    tensors.update(vae_to_ldm(pipe.vae.state_dict(), len(pipe.vae.config.up_block_types)))
    tensors.update(clip_to_ldm(pipe.text_encoder.state_dict()))
    tensors.update(open_clip_to_ldm(pipe.text_encoder_2.state_dict()))
    tensors = {k: v.contiguous() for k, v in tensors.items()}

    # The configs and tokenizers, without weights: tiny.save writes the repo layout of the ONNX fixtures.
    if os.path.exists(out):
        shutil.rmtree(out)
    root = os.path.join(out, "_torch")
    tiny.PIPELINES = {"sdxl": tiny.PIPELINES["sdxl"]}
    tiny.save(root)
    shutil.copytree(os.path.join(root, "sdxl"), out, dirs_exist_ok=True)
    shutil.rmtree(root)
    for weights in glob.glob(os.path.join(out, "*", "*.safetensors")) + glob.glob(os.path.join(out, "*", "*.bin")):
        os.remove(weights)
    tiny.strip_local_paths(out)
    path = os.path.join(out, FILE)
    save_file(tensors, path)

    # diffusers reads the file back to the same weights.
    loaded = StableDiffusionXLPipeline.from_single_file(path, config=out)
    # The tiny text encoders have the same width, so from_single_file takes the second one for a CLIP-L as well
    # (it tells them apart by the width of the position embedding). Check it with the OpenCLIP conversion of diffusers.
    from diffusers.loaders.single_file_utils import convert_open_clip_checkpoint
    open_clip = convert_open_clip_checkpoint(pipe.text_encoder_2, tensors, prefix="conditioner.embedders.1.model.")
    for name in ("unet", "vae", "text_encoder", "text_encoder_2"):
        expected = getattr(pipe, name).state_dict()
        actual = open_clip if name == "text_encoder_2" else getattr(loaded, name).state_dict()
        if name == "text_encoder_2":
            expected = text_model(expected)
        expected = {k: v for k, v in expected.items() if "position_ids" not in k}
        actual = {k: v for k, v in actual.items() if "position_ids" not in k}
        assert set(actual) == set(expected), (name, set(actual) ^ set(expected))
        for key, value in expected.items():
            assert torch.equal(actual[key], value), (name, key)
        print(f"  {name}: {len(expected)} tensors match")
    print(f"wrote {path} ({len(tensors)} tensors)")


README = """---
license: apache-2.0
library_name: diffusers
tags:
- stable-diffusion-xl
- tiny-random
---
# Tiny random Stable Diffusion XL pipeline (single file)

Random weights, for tests only. The images it makes are noise.

The weights of [julienkay/tiny-stable-diffusion-xl-pipe-onnx](https://huggingface.co/julienkay/tiny-stable-diffusion-xl-pipe-onnx)
(the dummy components of the diffusers test `tests/pipelines/stable_diffusion_xl/test_stable_diffusion_xl.py`) in one
`tiny-sdxl.safetensors` file, in the layout of the original Stability AI checkpoints. The folders hold the diffusers
configs and tokenizers, so the repository also serves as the `config` of `from_single_file`:

```python
StableDiffusionXLPipeline.from_single_file("tiny-sdxl.safetensors", config="julienkay/tiny-stable-diffusion-xl-pipe-single-file")
```

The regression tests of [tools.doji.diffusers](https://github.com/julienkay/com.doji.diffusers) use it.
`tools/tiny_pipelines/make_tiny_sdxl_single_file.py` in that repository makes it.
"""


def upload(out):
    from huggingface_hub import HfApi

    with open(os.path.join(out, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(README)
    api = HfApi()
    api.create_repo(REPO, exist_ok=True)
    commit = api.upload_folder(repo_id=REPO, folder_path=out, commit_message="Tiny SDXL pipeline as one safetensors file")
    print(commit.oid)


if __name__ == "__main__":
    command, out = sys.argv[1], sys.argv[2]
    {"write": write, "upload": upload}[command](out)
