"""
A tiny random RD Flow 64 and reference data for the RD Flow tests of tools.doji.diffusers (TinyRDFlowTest.cs).

  tiny-rd-flow.safetensors        a tiny random PixelFlowModel of rdflow (github.com/Retro-Diffusion/rd-flow-64), in
                                  float16 as rd-flow-64.safetensors, on a 16 x 16 grid
  config.json                     its config, in the layout of the config.json of Retro-Diffusion/rd-flow-64
  tiny_qwen3vl_text_encoder.gguf  the tiny random Qwen3-VL language model of make_tiny_flux3_gguf.py (3 layers); the
                                  prompt reader reads the first 2

The references run the code of rdflow, in float32 on the CPU, with the values the float16 file holds:

  rd_flow_forward_*   one guided forward pass (a conditional and an unconditional row) with a palette and a self-
                      conditioning input: the predicted image and the pointer logits
  rd_flow_text_*      the prompt reader on the caption, with the tokenizer of doji-tech/tiny-flux2-klein-pipe-onnx
                      (the tokenizer of Qwen3)
  rd_flow_sample_*    rdflow.flow.sample from fixed noise: the palette and the pointer tokens

rdflow is not on PyPI: give the path of a checkout of github.com/Retro-Diffusion/rd-flow-64 at RDFLOW_COMMIT.

  .venv/Scripts/python make_tiny_rd_flow.py write <out> <rd-flow-64 checkout>
  .venv/Scripts/python make_tiny_rd_flow.py upload <out>
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiny_gguf as gguf  # noqa: E402
import make_tiny_flux3_gguf as flux3  # noqa: E402
import make_tiny_pipelines as tiny  # noqa: E402

REPO = "doji-tech/tiny-rd-flow-64"
RDFLOW_COMMIT = "5ba5abdb5f07f8fe0c5a292c25b36a18a984d85b"
TOKENIZER_REPO = "doji-tech/tiny-flux2-klein-pipe-onnx"

README = """---
license: mit
tags:
- rd-flow-64
- tiny-random
---
# Tiny random RD Flow 64

Random weights, for tests only. The images they make are noise. The files have the layout of
`Retro-Diffusion/rd-flow-64`, on a 16 x 16 grid.

- `tiny-rd-flow.safetensors` and `config.json`: a tiny random `PixelFlowModel` of
  [rdflow](https://github.com/Retro-Diffusion/rd-flow-64), in float16. The weights are random, not derived from RD Flow 64.
- `tiny_qwen3vl_text_encoder.gguf`: a tiny random Qwen3-VL language model with the tensor names and metadata of llama.cpp.

The RD Flow tests of [tools.doji.diffusers](https://github.com/julienkay/com.doji.diffusers) use them.
`tools/tiny_pipelines/make_tiny_rd_flow.py` in that repository makes them.
"""

# The tiny model: a 16 x 16 grid (windows of 8, so the 8 x 8 level has one window and the shift wraps), a 4 x 4 core,
# heads of 16, and the text width of the tiny Qwen3-VL model.
FLOW = dict(size=16, d0=16, d1=32, d2=64, dc=64, head_dim=16, depth0=2, depth1=2, depth2=2, depth_core=2, window=8,
            mlp_ratio=3.0, text_dim=32, n_registers=4, n_styles=8, n_sources=16, dk=16, colour_freqs=8,
            colour_hidden=32, rope_theta=100.0, core_level=2, palette_tokens=True, attrs=True, text_adapter=2,
            self_cond=True, bg_mode=True)
TEXT_LAYERS = 2
SAMPLER = dict(steps=16, guidance=4.0, guidance_interval=[0.0, 0.9], shift=3.0)
CAPTION = "A small red potion bottle with a cork, a white highlight and a dark outline."
FORWARD_TEXT, FORWARD_PALETTE = 7, 32
SAMPLE_IMAGES = 2


def random_model():
    from rdflow.model import FlowConfig, PixelFlowModel

    torch.manual_seed(0)
    model = PixelFlowModel(FlowConfig(**FLOW)).eval()
    # Many weights start at zero (adaLN tables and projections, registers, modality, null text): give every weight a
    # random value, so each one matters.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                p.normal_(0.0, 1.0 / np.sqrt(p.shape[-1]))
            elif name.endswith(".w"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.normal_(0.0, 0.1)
    # The file is float16: the references use the values it holds.
    state = {k: v.half() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.float() for k, v in state.items()})
    return model, state


def palette(colours):
    from rdflow.flow import palette_dict
    return palette_dict(colours, "cpu")


def forward(model):
    g = torch.Generator().manual_seed(1)
    n = FLOW["size"]
    x_t = torch.randn(1, n, n, 4, generator=g).expand(2, -1, -1, -1).contiguous()
    sc = torch.randn(1, n, n, 4, generator=g).expand(2, -1, -1, -1).contiguous()
    t = torch.tensor([0.4, 0.4])
    text = torch.randn(1, FORWARD_TEXT, FLOW["text_dim"], generator=g)
    text = torch.cat([text, text])
    # Row 0 has text, its last two tokens padding; row 1 is the unconditional row (no text).
    mask = torch.ones(2, FORWARD_TEXT, dtype=torch.bool)
    mask[0, -2:] = False
    mask[1] = False
    bg = torch.tensor([2, 2])
    colours = torch.randint(0, 256, (FORWARD_PALETTE, 3), generator=g).numpy().astype(np.uint8)
    colours = np.unique(colours, axis=0)
    pal = palette([colours, colours])
    style = torch.zeros(2, dtype=torch.long)
    source = torch.full((2,), 6, dtype=torch.long)
    attrs = torch.zeros(2, 4, dtype=torch.long)
    with torch.no_grad():
        x, feats = model(x_t, t, style, source, text, mask, pal=pal, attrs=attrs, sc=sc, bg=bg)
        logits = model.pointer_logits(feats, pal["rgb"], pal["valid"], pal["ramp"], pal["level"])
    k = len(colours)
    p = "rd_flow_forward"
    tiny.save_values(f"{p}_sample", x_t[:1])
    tiny.save_values(f"{p}_self_cond", sc[:1])
    tiny.save_values(f"{p}_text", text[:1])
    tiny.save_values(f"{p}_text_mask", mask[:1].float())
    tiny.save_values(f"{p}_palette", colours)
    tiny.save_values(f"{p}_palette_ramp", pal["ramp"][0, :k])
    tiny.save_values(f"{p}_palette_level", pal["level"][0, :k])
    tiny.save_values(f"{p}_output", x)
    tiny.save_values(f"{p}_logits", logits[:, :, :1 + k])


def text_encoder(out):
    """The tiny Qwen3-VL model of make_tiny_flux3_gguf.py, and rdflow's prompt reader on it: the caption without a
    chat template, the first TEXT_LAYERS layers, the final norm, then an RMS norm without weight per token."""
    from transformers import AutoTokenizer, Qwen3VLTextConfig, Qwen3VLTextModel

    model = flux3.text_encoder(out)  # writes tiny_qwen3vl_text_encoder.gguf (and Q8_0) and the FLUX.3 references
    os.remove(os.path.join(out, "tiny_qwen3vl_text_encoder_q8_0.gguf"))
    config = Qwen3VLTextConfig(**flux3.QWEN3VL)
    config.num_hidden_layers = TEXT_LAYERS
    reader = Qwen3VLTextModel(config).eval()
    reader.load_state_dict(model.state_dict(), strict=False)
    tok = AutoTokenizer.from_pretrained(TOKENIZER_REPO, subfolder="tokenizer")
    e = tok([CAPTION], return_tensors="pt")
    with torch.no_grad():
        h = reader(input_ids=e["input_ids"], attention_mask=e["attention_mask"], use_cache=False).last_hidden_state
    h = torch.nn.functional.rms_norm(h.float(), (h.shape[-1],))
    tiny.save_values("rd_flow_text_input_ids", e["input_ids"])
    tiny.save_values("rd_flow_text_features", h)
    return h, e["attention_mask"].bool()


LOCKED_PALETTE = ["#1a1c2c", "#5d275d", "#b13e53", "#ef7d57", "#ffcd75", "#a7f070", "#38b764", "#257179",
                  "#29366f", "#3b5dc9", "#41a6f6", "#73eff7", "#f4f4f4", "#94b0c2", "#566c86", "#333c57"]


def sample(model, text, mask):
    """rdflow.flow.sample from fixed noise, once with the palette that the model chooses and once with a locked
    palette (in the ramp order of rdflow.pipeline.parse_hex): the image that each step ends with, the palette and the
    pointer tokens. For the free run, also the model's guess that the palette comes from, and that palette."""
    import rdflow.flow as flow
    from rdflow.pipeline import parse_hex

    n = FLOW["size"]
    g = torch.Generator().manual_seed(2)
    noise = torch.randn(SAMPLE_IMAGES, n, n, 4, generator=g)
    bg = torch.full((SAMPLE_IMAGES,), 2, dtype=torch.long)
    tiny.save_values("rd_flow_sample_noise", noise)
    extract = flow.extract_palette
    calls = []

    def recording(x, **kw):
        result = extract(x, **kw)
        calls.append((x.clone(), result))
        return result

    for name, lock in (("rd_flow_sample", None), ("rd_flow_locked", [parse_hex(LOCKED_PALETTE)] * SAMPLE_IMAGES)):
        # The image that each step starts from is the sample input of the model in that step (conditional rows).
        starts = []
        hook = model.register_forward_pre_hook(lambda m, args: starts.append(args[0][:SAMPLE_IMAGES].clone()))
        flow.extract_palette = recording
        out = flow.sample(model, text.expand(SAMPLE_IMAGES, -1, -1), mask.expand(SAMPLE_IMAGES, -1), noise, bg,
                          steps=SAMPLER["steps"], guidance=SAMPLER["guidance"],
                          interval=tuple(SAMPLER["guidance_interval"]), shift=SAMPLER["shift"], lock_palette=lock)
        flow.extract_palette = extract
        hook.remove()
        tiny.save_values(f"{name}_steps", torch.stack(starts[1:]))
        tiny.save_values(f"{name}_palette", out["pal"])
        tiny.save_values(f"{name}_tokens", out["tokens"])
    tiny.save_values("rd_flow_extract_input", calls[0][0])
    tiny.save_values("rd_flow_extract_palette", calls[0][1])


def write(out, rdflow):
    from safetensors.torch import save_file

    sys.path.insert(0, os.path.abspath(rdflow))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(README)
    model, state = random_model()
    save_file(state, os.path.join(out, "tiny-rd-flow.safetensors"))
    config = {
        "model": "tiny random RD Flow 64",
        "resolution": FLOW["size"],
        "dtype": "float16",
        "text_encoder": {"layers": TEXT_LAYERS, "max_tokens": 512},
        "sampler": SAMPLER,
        "config": FLOW,
    }
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    forward(model)
    text, mask = text_encoder(out)
    sample(model, text, mask)


def upload(out):
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(REPO, exist_ok=True)
    commit = api.upload_folder(repo_id=REPO, folder_path=out,
                               allow_patterns=["*.gguf", "*.safetensors", "config.json", "README.md"],
                               commit_message="Tiny random RD Flow 64 and Qwen3-VL text encoder")
    print(f"{REPO} @ {commit.oid}")


if __name__ == "__main__":
    command, folder = sys.argv[1], os.path.abspath(sys.argv[2])
    if command == "upload":
        upload(folder)
    else:
        write(folder, sys.argv[3])
