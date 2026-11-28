"""
Tiny GGUF files and reference data for the GGUF tests of tools.doji.diffusers (TinyFlux2GgufTest.cs).

  tiny_flux2_transformer.gguf   the transformer of the tiny FLUX.2 [klein] pipeline (make_tiny_pipelines.py), with
                                the tensor names of Black Forest Labs, as the GGUF files of unsloth/FLUX.2-klein-4B-GGUF
  tiny_qwen3_text_encoder.gguf  a tiny random Qwen3 model with the tensor names and metadata of llama.cpp
  *_q8_0.gguf                   the same in Q8_0, for the matrices whose rows fit the blocks of 32 values

The references of the Q8_0 files come from diffusers and transformers with the values the files hold, so the C#
models must match them as closely as those of the F32 files. The files go to <out> with a model card, for the
repository julienkay/tiny-flux2-klein-pipe-gguf, and the reference data to Tests/Editor/Resources.

  .venv/Scripts/python make_tiny_gguf.py write <out>
  .venv/Scripts/python make_tiny_gguf.py upload <out>
"""
import copy
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiny_pipelines as tiny  # noqa: E402

REPO = "julienkay/tiny-flux2-klein-pipe-gguf"
OUT = None  # set by main

README = """---
license: apache-2.0
tags:
- gguf
- flux2
- qwen3
- tiny-random
---
# Tiny random FLUX.2 Klein GGUF files

Random weights, for tests only. The images they make are noise.

- `tiny_flux2_transformer.gguf`: the transformer of
  [julienkay/tiny-flux2-klein-pipe-onnx](https://huggingface.co/julienkay/tiny-flux2-klein-pipe-onnx), with the tensor
  names of Black Forest Labs, as the GGUF files of `unsloth/FLUX.2-klein-4B-GGUF`.
- `tiny_qwen3_text_encoder.gguf`: a tiny random Qwen3 model with the tensor names and metadata of llama.cpp.
- `*_q8_0.gguf`: the same files in Q8_0.

The GGUF tests of [tools.doji.diffusers](https://github.com/julienkay/com.doji.diffusers) use them.
`tools/tiny_pipelines/make_tiny_gguf.py` in that repository makes them.
"""

# The tiny text encoder: 3 layers, grouped-query attention, and the hidden states of layer 1 and of the last layer,
# which transformers gives after the final norm.
# Its matrices have rows of 32 or 64 values, so the Q8_0 file has all of them in blocks.
QWEN3 = dict(vocab_size=1000, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
             num_key_value_heads=1, head_dim=16, max_position_embeddings=512)
QWEN3_OUT_LAYERS = (1, 3)
QWEN3_TOKENS, QWEN3_PADDING = 20, 6


class Q8:
    """A tensor in Q8_0 blocks, as ggml's quantize_row_q8_0_ref writes them: per 32 values a float16 scale
    d = max|x| / 127, then the 32 values round(x / d) as int8."""

    def __init__(self, array):
        array = np.asarray(array, dtype=np.float32)
        self.shape = array.shape
        blocks = array.reshape(-1, 32)
        d = np.abs(blocks).max(axis=1, keepdims=True) / 127
        inverse = np.divide(1, d, out=np.zeros_like(d), where=d != 0)
        scaled = blocks * inverse
        q = (np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)).astype(np.int8)  # roundf: halves away from zero
        d16 = d.astype(np.float16)
        self.raw = b"".join(s.tobytes() + v.tobytes() for s, v in zip(d16, q))
        # The values that the file holds, which the reference outputs use.
        self.dequantized = (d16.astype(np.float32) * q).reshape(self.shape)


def quantize(tensors):
    """Q8_0 for the matrices whose rows are a multiple of 32 values, F32 for the rest, as llama.cpp keeps tensors
    that do not fit the blocks. Returns the tensors of the file and the values they hold."""
    out = {name: Q8(a) if a.ndim == 2 and a.shape[1] % 32 == 0 else a for name, a in tensors.items()}
    values = {name: t.dequantized if isinstance(t, Q8) else t for name, t in out.items()}
    print(f"  {sum(isinstance(t, Q8) for t in out.values())} of {len(out)} tensors in Q8_0")
    return out, values


def write_gguf(path, metadata, tensors):
    """A GGUF file of version 3. `tensors` maps names to F32 arrays in their torch shape, or to Q8 tensors."""
    alignment = 32

    def string(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def value(v):
        if isinstance(v, str):
            return struct.pack("<I", 8) + string(v)
        if isinstance(v, float):
            return struct.pack("<If", 6, v)
        if isinstance(v, (list, tuple)):  # an array of int32
            return struct.pack("<IIQ", 9, 5, len(v)) + b"".join(struct.pack("<i", i) for i in v)
        return struct.pack("<II", 4, v)  # uint32, as llama.cpp writes counts

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, v in metadata.items():
        header += string(key) + value(v)
    data, offset = b"", 0
    for name, tensor in tensors.items():
        if isinstance(tensor, Q8):
            shape, kind, raw = tensor.shape, 8, tensor.raw
        else:
            array = np.ascontiguousarray(tensor, dtype=np.float32)
            shape, kind, raw = array.shape, 0, array.tobytes()
        # GGUF lists the dimensions innermost first: (out, in) of torch is (in, out).
        header += string(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
        header += struct.pack("<IQ", kind, offset)
        padding = (-len(raw)) % alignment
        data += raw + b"\0" * padding
        offset += len(raw) + padding
    header += b"\0" * ((-len(header)) % alignment)
    with open(path, "wb") as f:
        f.write(header + data)
    print(f"  wrote {os.path.basename(path)} ({len(header) + len(data)} bytes)")


def to_bfl(state_dict):
    """The tensors of diffusers' Flux2Transformer2DModel with the names of Black Forest Labs: the inverse of
    diffusers' convert_flux2_transformer_checkpoint_to_diffusers."""
    renames = {
        "x_embedder": "img_in", "context_embedder": "txt_in",
        "time_guidance_embed.timestep_embedder.linear_1": "time_in.in_layer",
        "time_guidance_embed.timestep_embedder.linear_2": "time_in.out_layer",
        "double_stream_modulation_img.linear": "double_stream_modulation_img.lin",
        "double_stream_modulation_txt.linear": "double_stream_modulation_txt.lin",
        "single_stream_modulation.linear": "single_stream_modulation.lin",
        "proj_out": "final_layer.linear",
    }
    double = {
        "attn.norm_q": "img_attn.norm.query_norm", "attn.norm_k": "img_attn.norm.key_norm", "attn.to_out.0": "img_attn.proj",
        "ff.linear_in": "img_mlp.0", "ff.linear_out": "img_mlp.2",
        "attn.norm_added_q": "txt_attn.norm.query_norm", "attn.norm_added_k": "txt_attn.norm.key_norm",
        "attn.to_add_out": "txt_attn.proj", "ff_context.linear_in": "txt_mlp.0", "ff_context.linear_out": "txt_mlp.2",
    }
    single = {"attn.to_qkv_mlp_proj": "linear1", "attn.to_out": "linear2", "attn.norm_q": "norm.query_norm", "attn.norm_k": "norm.key_norm"}
    sd = {k: v.detach().float().numpy() for k, v in state_dict.items()}
    out = {}
    for key in list(sd):
        module, param = key.rsplit(".", 1)
        if module in renames:
            out[f"{renames[module]}.{param}"] = sd.pop(key)
        elif module == "norm_out.linear":
            scale, shift = np.split(sd.pop(key), 2, axis=0)
            out["final_layer.adaLN_modulation.1.weight"] = np.concatenate([shift, scale], axis=0)
    for prefix, blocks, names in [("transformer_blocks", "double_blocks", double), ("single_transformer_blocks", "single_blocks", single)]:
        for key in [k for k in list(sd) if k.startswith(prefix + ".")]:
            parts = key.split(".")
            index, module, param = parts[1], ".".join(parts[2:-1]), parts[-1]
            if module in names:
                name = names[module]
                out[f"{blocks}.{index}.{name}.{'scale' if 'norm' in name else param}"] = sd.pop(key)
        for index in sorted({k.split(".")[1] for k in sd if k.startswith(prefix + ".")}):
            for stream, (q, k, v) in [("img_attn", ("attn.to_q", "attn.to_k", "attn.to_v")),
                                      ("txt_attn", ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"))]:
                p = f"{prefix}.{index}."
                out[f"double_blocks.{index}.{stream}.qkv.weight"] = np.concatenate(
                    [sd.pop(p + q + ".weight"), sd.pop(p + k + ".weight"), sd.pop(p + v + ".weight")], axis=0)
    assert not sd, f"tensors without a BFL name: {sorted(sd)}"
    return out


def transformer():
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers

    print("tiny_flux2_transformer")
    pipe = tiny.build("flux2")
    model = pipe.transformer
    bfl = to_bfl(model.state_dict())
    # The names must give the weights of diffusers back through its own converter.
    back = convert_flux2_transformer_checkpoint_to_diffusers({k: torch.from_numpy(v.copy()) for k, v in bfl.items()})
    for key, value in model.state_dict().items():
        assert torch.equal(back[key], value), key
    write_gguf(os.path.join(OUT, "tiny_flux2_transformer.gguf"), {"general.architecture": "flux"}, bfl)

    prefix = "tiny_flux2"
    load = lambda name: np.loadtxt(os.path.join(tiny.RESOURCES, name + ".txt"), delimiter=",", dtype=np.float32)
    channels = model.config.in_channels
    grid = tiny.FLUX2["size"] // (pipe.vae_scale_factor * 2)
    latents = torch.from_numpy(load(f"{prefix}_latents").reshape(1, channels, grid, grid))
    embeds = torch.from_numpy(load(f"{prefix}_prompt_embeds").reshape(1, 512, -1))
    timestep = torch.from_numpy(load(f"{prefix}_transformer_timestep").reshape(1))

    def run(m):
        with torch.no_grad():
            return m(hidden_states=pipe._pack_latents(latents), encoder_hidden_states=embeds, timestep=timestep,
                     img_ids=pipe._prepare_latent_ids(latents), txt_ids=pipe._prepare_text_ids(embeds), guidance=None,
                     return_dict=False)[0].numpy()

    # The weights are those of the tiny pipeline: they give its reference output on its reference inputs.
    diff = np.abs(run(model).flatten() - load(f"{prefix}_transformer_output")).max()
    print(f"  max diff to {prefix}_transformer_output: {diff:.2e}")
    assert diff < 1e-5

    # Q8_0: the reference is diffusers with the values the file holds.
    q8, values = quantize(bfl)
    write_gguf(os.path.join(OUT, "tiny_flux2_transformer_q8_0.gguf"), {"general.architecture": "flux"}, q8)
    quantized = copy.deepcopy(model)
    quantized.load_state_dict(convert_flux2_transformer_checkpoint_to_diffusers({k: torch.from_numpy(v.copy()) for k, v in values.items()}))
    out = run(quantized)
    print(f"  Q8_0 changes the output by up to {np.abs(out - run(model)).max():.2e}")
    tiny.save_values(f"{prefix}_gguf_q8_0_transformer_output", out)


def text_encoder():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    print("tiny_qwen3_text_encoder")
    torch.manual_seed(0)
    config = Qwen3Config(**QWEN3)
    model = Qwen3ForCausalLM(config).eval()
    names = {
        "model.embed_tokens": "token_embd", "model.norm": "output_norm",
        "input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
        "self_attn.k_norm": "attn_k_norm", "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
    }
    tensors, hf_names = {}, {}
    for key, value in model.state_dict().items():
        if key == "lm_head.weight":
            continue
        module, param = key.rsplit(".", 1)
        if module.startswith("model.layers."):
            index, rest = module[len("model.layers."):].split(".", 1)
            name = f"blk.{index}.{names[rest]}"
        else:
            name = names[module]
        tensors[f"{name}.{param}"] = value.detach().float().numpy()
        hf_names[f"{name}.{param}"] = key
    a = "qwen3"
    metadata = {
        "general.architecture": a,
        f"{a}.context_length": config.max_position_embeddings,
        f"{a}.embedding_length": config.hidden_size,
        f"{a}.feed_forward_length": config.intermediate_size,
        f"{a}.block_count": config.num_hidden_layers,
        f"{a}.attention.head_count": config.num_attention_heads,
        f"{a}.attention.head_count_kv": config.num_key_value_heads,
        f"{a}.attention.key_length": config.head_dim,
        f"{a}.attention.value_length": config.head_dim,
        f"{a}.attention.layer_norm_rms_epsilon": float(config.rms_norm_eps),
        f"{a}.rope.freq_base": float(config.rope_parameters["rope_theta"]),
    }
    write_gguf(os.path.join(OUT, "tiny_qwen3_text_encoder.gguf"), metadata, tensors)

    # Right padding, as the pipeline pads the prompt.
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(0, config.vocab_size, (1, QWEN3_TOKENS), generator=generator)
    attention_mask = torch.ones(1, QWEN3_TOKENS, dtype=torch.int64)
    attention_mask[:, -QWEN3_PADDING:] = 0

    def embeds(m):
        with torch.no_grad():
            out = m(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        # As diffusers' _get_qwen3_prompt_embeds: the hidden states of the layers, concatenated per token.
        return torch.cat([out.hidden_states[k] for k in QWEN3_OUT_LAYERS], dim=-1)

    tiny.save_values("tiny_qwen3_gguf_input_ids", input_ids)
    tiny.save_values("tiny_qwen3_gguf_attention_mask", attention_mask)
    tiny.save_values("tiny_qwen3_gguf_prompt_embeds", embeds(model))

    # Q8_0: the reference is transformers with the values the file holds.
    q8, values = quantize(tensors)
    write_gguf(os.path.join(OUT, "tiny_qwen3_text_encoder_q8_0.gguf"), metadata, q8)
    quantized = copy.deepcopy(model)
    quantized.load_state_dict({hf_names[k]: torch.from_numpy(v.copy()) for k, v in values.items()}, strict=False)
    tiny.save_values("tiny_qwen3_gguf_q8_0_prompt_embeds", embeds(quantized))


def upload(out):
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(REPO, exist_ok=True)
    commit = api.upload_folder(repo_id=REPO, folder_path=out, allow_patterns=["*.gguf", "README.md"],
                               commit_message="Tiny random GGUF files of the FLUX.2 Klein transformer and a Qwen3 text encoder")
    print(f"{REPO} @ {commit.oid}")


if __name__ == "__main__":
    command, OUT = sys.argv[1], os.path.abspath(sys.argv[2])
    if command == "upload":
        upload(OUT)
    else:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
            f.write(README)
        transformer()
        text_encoder()
