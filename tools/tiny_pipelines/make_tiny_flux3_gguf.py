"""
Tiny GGUF files and reference data for the FLUX.3 [klein] GGUF tests of tools.doji.diffusers (TinyFlux3GgufTest.cs).

  tiny_flux3_transformer.gguf   a tiny random diffusers Flux3Transformer2DModel (flow map, as FLUX.3 [klein]), with
                                the tensor names of Black Forest Labs and the prefix model.diffusion_model., as the
                                GGUF files of AtomicChat/FLUX-3-Image-Klein-GGUF
  tiny_qwen3vl_text_encoder.gguf  a tiny random Qwen3-VL language model with the tensor names and metadata of llama.cpp
  *_q8_0.gguf                   the same in Q8_0, for the matrices whose rows fit the blocks of 32 values
  tiny_flux3_vae.safetensors    a tiny random diffusers AutoencoderKLFlux2, the VAE of FLUX.2 and FLUX.3, with the
                                tensor names of diffusers
  tiny_flux3_ae.safetensors     the same with the tensor names of Black Forest Labs, as ae.safetensors

The pipeline reference runs the three of them as diffusers' Flux3DistilledModularPipeline does, with the tokenizer of
doji-tech/tiny-flux2-klein-pipe-onnx (the tokenizer of Qwen3).

The references of the Q8_0 files come from diffusers and transformers with the values the files hold. The files go to
<out> with a model card, for the repository doji-tech/tiny-flux3-klein-pipe-gguf, and the reference data to
Tests/Editor/Resources.

  .venv/Scripts/python make_tiny_flux3_gguf.py write <out>
  .venv/Scripts/python make_tiny_flux3_gguf.py upload <out>
"""
import copy
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiny_gguf as gguf  # noqa: E402
import make_tiny_pipelines as tiny  # noqa: E402

REPO = "doji-tech/tiny-flux3-klein-pipe-gguf"

README = """---
license: apache-2.0
tags:
- gguf
- flux3
- qwen3-vl
- tiny-random
---
# Tiny random FLUX.3 Klein files

Random weights, for tests only. The images they make are noise. The files have the layout of
`AtomicChat/FLUX-3-Image-Klein-GGUF`.

- `tiny_flux3_transformer.gguf`: a tiny random diffusers `Flux3Transformer2DModel` (a flow map, as FLUX.3 [klein]),
  with the tensor names of Black Forest Labs and the prefix `model.diffusion_model.`.
- `tiny_qwen3vl_text_encoder.gguf`: a tiny random Qwen3-VL language model with the vocabulary of Qwen3-VL and the
  tensor names and metadata of llama.cpp.
- `*_q8_0.gguf`: the same files in Q8_0.
- `tiny_flux3_vae.safetensors`: a tiny random diffusers `AutoencoderKLFlux2`, with the tensor names of diffusers.
- `tiny_flux3_ae.safetensors`: the same VAE with the tensor names of Black Forest Labs, as `ae.safetensors`.

The FLUX.3 tests of [tools.doji.diffusers](https://github.com/julienkay/com.doji.diffusers) use them.
`tools/tiny_pipelines/make_tiny_flux3_gguf.py` in that repository makes them.
"""

# The tiny transformer: inner 32 (2 heads of 16), 4 rope axes of 4, one per-mode block per mode and two joint blocks.
FLUX3 = dict(in_channels=8, cond_in_channels=8, num_layers=1, num_single_layers=2, attention_head_dim=16,
             num_attention_heads=2, joint_attention_dim=64, timestep_channels=32, mlp_ratio=3.0,
             axes_dims_rope=(4, 4, 4, 4), rope_theta=10000, flow_map=True)
FLUX3_GRID, FLUX3_TEXT = 4, 12
FLUX3_TIMESTEP, FLUX3_TARGET = 0.7, 0.4

# The tiny Qwen3-VL language model: the vocabulary of Qwen3-VL, so that the pipeline test can use its tokenizer, 3 layers, grouped-query attention, multimodal rotary sections of 2, 3 and 3
# frequencies (head 16), and the hidden states of layers 1 and 2. 20 tokens, the last 6 of them padding.
QWEN3VL = dict(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
               num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
               rope_parameters={"rope_type": "default", "rope_theta": 5000000.0, "mrope_section": [2, 3, 3],
                                "mrope_interleaved": True})
QWEN3VL_OUT_LAYERS = (1, 2)
QWEN3VL_TOKENS, QWEN3VL_PADDING = 20, 6

PREFIX = "model.diffusion_model."


def to_bfl(state_dict):
    """The tensors of diffusers' Flux3Transformer2DModel with the names of Black Forest Labs: the inverse of
    diffusers' convert_flux3_transformer_checkpoint_to_diffusers."""
    exact = {
        "timestep_embedder.linear_1.weight": "time_in.in_layer.weight",
        "timestep_embedder.linear_2.weight": "time_in.out_layer.weight",
        "target_timestep_embedder.linear_1.weight": "ref_time_in.in_layer.weight",
        "target_timestep_embedder.linear_2.weight": "ref_time_in.out_layer.weight",
        "proj_out.weight": "final_layer.image.linear.weight",
    }
    prefixes = {"x_embedders.": "emb_in.", "context_embedder.": "txt_in.", "mode_blocks.": "content_mode_blocks.",
                "single_transformer_blocks.": "single_blocks."}
    block = {
        "attn.to_q.weight": "q_proj.weight", "attn.to_k.weight": "k_proj.weight", "attn.to_v.weight": "v_proj.weight",
        "attn.to_out.0.weight": "attn_out.weight", "attn.norm_q.weight": "norm.query_norm.scale",
        "attn.norm_k.weight": "norm.key_norm.scale", "ff.linear_in.weight": "mlp_in.weight",
        "ff.linear_out.weight": "mlp_out.weight",
    }
    out = {}
    for key, value in state_dict.items():
        value = value.detach().float().numpy()
        if key in exact:
            out[exact[key]] = value
            continue
        if key == "norm_out.linear.weight":
            scale, shift = np.split(value, 2, axis=0)
            out["final_layer.image.adaLN_modulation.1.weight"] = np.concatenate([shift, scale], axis=0)
            continue
        name = key
        for old, new in prefixes.items():
            if name.startswith(old):
                name = new + name[len(old):]
                break
        name = name.replace(".linear.weight", ".lin.weight")
        for old, new in block.items():
            if name.endswith(old):
                name = name[:-len(old)] + new
                break
        out[name] = value
    return out


def ids(rows, columns, scale):
    """diffusers' _prepare_image_ids: (t, h, w, l) = (0, y * scale, x * scale, 0), row by row."""
    return torch.tensor([[0, y * scale, x * scale, 0] for y in range(rows) for x in range(columns)], dtype=torch.float32)


def transformer(out):
    from diffusers import Flux3Transformer2DModel
    from diffusers.loaders.single_file_utils import convert_flux3_transformer_checkpoint_to_diffusers

    print("tiny_flux3_transformer")
    torch.manual_seed(0)
    model = Flux3Transformer2DModel(**FLUX3).eval()
    bfl = to_bfl(model.state_dict())
    # The names must give the weights of diffusers back through its own converter.
    back = convert_flux3_transformer_checkpoint_to_diffusers({k: torch.from_numpy(v.copy()) for k, v in bfl.items()})
    assert set(back) == set(model.state_dict()), set(back) ^ set(model.state_dict())
    for key, value in model.state_dict().items():
        assert torch.equal(back[key], value), key
    gguf.write_gguf(os.path.join(out, "tiny_flux3_transformer.gguf"), {"general.architecture": "flux"},
                    {PREFIX + k: v for k, v in bfl.items()})

    generator = torch.Generator().manual_seed(0)
    tokens = FLUX3_GRID * FLUX3_GRID
    hidden_states = torch.randn(1, tokens, FLUX3["in_channels"], generator=generator)
    encoder_hidden_states = torch.randn(1, FLUX3_TEXT, FLUX3["joint_attention_dim"], generator=generator)
    img_ids = ids(FLUX3_GRID, FLUX3_GRID, 0.5)
    # diffusers' _prepare_text_ids: (0, 0, 0, l).
    txt_ids = torch.tensor([[0, 0, 0, l] for l in range(FLUX3_TEXT)], dtype=torch.float32)
    timestep, target = torch.tensor([FLUX3_TIMESTEP]), torch.tensor([FLUX3_TARGET])

    def run(m):
        with torch.no_grad():
            return m(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, timestep=timestep,
                     img_ids=img_ids, txt_ids=txt_ids, target_timestep=target, return_dict=False)[0].numpy()

    p = "tiny_flux3_gguf"
    tiny.save_values(f"{p}_hidden_states", hidden_states)
    tiny.save_values(f"{p}_encoder_hidden_states", encoder_hidden_states)
    tiny.save_values(f"{p}_img_ids", img_ids)
    tiny.save_values(f"{p}_txt_ids", txt_ids)
    tiny.save_values(f"{p}_transformer_output", run(model))

    # Q8_0: the reference is diffusers with the values the file holds.
    q8, values = gguf.quantize(bfl)
    gguf.write_gguf(os.path.join(out, "tiny_flux3_transformer_q8_0.gguf"), {"general.architecture": "flux"},
                    {PREFIX + k: v for k, v in q8.items()})
    quantized = copy.deepcopy(model)
    quantized.load_state_dict(convert_flux3_transformer_checkpoint_to_diffusers({k: torch.from_numpy(v.copy()) for k, v in values.items()}))
    result = run(quantized)
    print(f"  Q8_0 changes the output by up to {np.abs(result - run(model)).max():.2e}")
    tiny.save_values(f"{p}_q8_0_transformer_output", result)
    return model


def text_encoder(out):
    from transformers import Qwen3VLTextConfig, Qwen3VLTextModel

    print("tiny_qwen3vl_text_encoder")
    torch.manual_seed(0)
    config = Qwen3VLTextConfig(**QWEN3VL)
    model = Qwen3VLTextModel(config).eval()
    names = {
        "embed_tokens": "token_embd", "norm": "output_norm",
        "input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
        "self_attn.k_norm": "attn_k_norm", "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
    }
    tensors, hf_names = {}, {}
    for key, value in model.state_dict().items():
        module, param = key.rsplit(".", 1)
        if module.startswith("layers."):
            index, rest = module[len("layers."):].split(".", 1)
            name = f"blk.{index}.{names[rest]}"
        else:
            name = names[module]
        tensors[f"{name}.{param}"] = value.detach().float().numpy()
        hf_names[f"{name}.{param}"] = key
    a = "qwen3vl"
    rope = config.rope_parameters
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
        f"{a}.rope.freq_base": float(rope["rope_theta"]),
        # llama.cpp writes four sections, the last one 0.
        f"{a}.rope.dimension_sections": list(rope["mrope_section"]) + [0],
    }
    gguf.write_gguf(os.path.join(out, "tiny_qwen3vl_text_encoder.gguf"), metadata, tensors)

    # Right padding, and the position ids of diffusers' _get_qwen3_vl_prompt_embeds: 0, 1, 2, ... with 1 for padding.
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(0, config.vocab_size, (1, QWEN3VL_TOKENS), generator=generator)
    attention_mask = torch.ones(1, QWEN3VL_TOKENS, dtype=torch.int64)
    attention_mask[:, -QWEN3VL_PADDING:] = 0
    position_ids = torch.arange(QWEN3VL_TOKENS)[None].masked_fill(attention_mask == 0, 1)

    def embeds(m):
        with torch.no_grad():
            result = m(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                       output_hidden_states=True, use_cache=False)
        # As diffusers: the hidden states of the layers, stacked per token.
        return torch.cat([result.hidden_states[k] for k in QWEN3VL_OUT_LAYERS], dim=-1)

    p = "tiny_qwen3vl_gguf"
    tiny.save_values(f"{p}_input_ids", input_ids)
    tiny.save_values(f"{p}_attention_mask", attention_mask)
    tiny.save_values(f"{p}_position_ids", position_ids)
    tiny.save_values(f"{p}_prompt_embeds", embeds(model))

    q8, values = gguf.quantize(tensors)
    gguf.write_gguf(os.path.join(out, "tiny_qwen3vl_text_encoder_q8_0.gguf"), metadata, q8)
    quantized = copy.deepcopy(model)
    quantized.load_state_dict({hf_names[k]: torch.from_numpy(v.copy()) for k, v in values.items()})
    tiny.save_values(f"{p}_q8_0_prompt_embeds", embeds(quantized))
    return model


# The tiny VAE: two blocks of 64 and 128 channels in 32 groups (scale factor 2) and two latent channels, so 8 packed
# channels. The second up block changes the channels, so it has a shortcut convolution.
VAE = dict(block_out_channels=(64, 128), layers_per_block=1, latent_channels=2, norm_num_groups=32,
           down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2)


def to_bfl_vae(state_dict, up_blocks):
    """The decoder of diffusers' AutoencoderKLFlux2 with the names of Black Forest Labs' ae.safetensors."""
    out = {}
    for key, value in state_dict.items():
        if not (key.startswith("decoder.") or key.startswith("post_quant_conv.") or key.startswith("bn.")):
            continue
        name = key
        if name.startswith("post_quant_conv."):
            name = "decoder." + name
        name = name.replace("decoder.mid_block.resnets.0.", "decoder.mid.block_1.").replace("decoder.mid_block.resnets.1.", "decoder.mid.block_2.")
        if name.startswith("decoder.mid_block.attentions.0."):
            rest = name[len("decoder.mid_block.attentions.0."):]
            module, param = rest.rsplit(".", 1)
            module = {"group_norm": "norm", "to_q": "q", "to_k": "k", "to_v": "v", "to_out.0": "proj_out"}[module]
            if module != "norm" and param == "weight":
                value = value[:, :, None, None]  # BFL's attention uses 1x1 convolutions
            name = f"decoder.mid.attn_1.{module}.{param}"
        name = name.replace("decoder.conv_norm_out.", "decoder.norm_out.").replace(".conv_shortcut.", ".nin_shortcut.")
        if name.startswith("decoder.up_blocks."):
            index, rest = name[len("decoder.up_blocks."):].split(".", 1)
            rest = rest.replace("resnets.", "block.").replace("upsamplers.0.", "upsample.")
            name = f"decoder.up.{up_blocks - 1 - int(index)}.{rest}"
        out[name] = value.contiguous()
    return out


def unpatchify_decode(vae, latents):
    """diffusers' Flux3 decode step: undo the batch norm and the 2x2 patches, then decode. latents (1, C, h, w)."""
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    z = latents * std + mean
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)
    with torch.no_grad():
        return vae.decode(z, return_dict=False)[0]


def vae(out):
    from diffusers import AutoencoderKLFlux2
    from safetensors.torch import save_file

    print("tiny_flux3_vae")
    torch.manual_seed(0)
    model = AutoencoderKLFlux2(**VAE).eval()
    # Random batch norm statistics, which a new model has as zeros and ones.
    generator = torch.Generator().manual_seed(1)
    model.bn.running_mean.copy_(torch.randn(model.bn.running_mean.shape, generator=generator) * 0.1)
    model.bn.running_var.copy_(torch.rand(model.bn.running_var.shape, generator=generator) + 0.5)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(state, os.path.join(out, "tiny_flux3_vae.safetensors"))
    save_file(to_bfl_vae(state, len(VAE["block_out_channels"])), os.path.join(out, "tiny_flux3_ae.safetensors"))
    print("  wrote tiny_flux3_vae.safetensors and tiny_flux3_ae.safetensors")

    latents = torch.randn(1, 4 * VAE["latent_channels"], 3, 5, generator=generator)
    tiny.save_values("tiny_flux3_vae_latents", latents)
    tiny.save_values("tiny_flux3_vae_image", unpatchify_decode(model, latents))
    return model


PIPELINE_SIZE, PIPELINE_STEPS = 16, 3


def pipeline(transformer_model, text_encoder_model, vae_model):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    print("tiny_flux3_pipeline")
    tokenizer = AutoTokenizer.from_pretrained(snapshot_download(tiny.FLUX2["repo"], revision=tiny.FLUX2["revision"]), subfolder="tokenizer")
    # diffusers' _get_qwen3_vl_prompt_embeds: the chat template, padded to a multiple of 80 tokens, the position of
    # the padding 1.
    text = f"<|im_start|>user\n{tiny.PROMPT}<|im_end|>\n<|im_start|>assistant\n"
    length = tokenizer(text, return_tensors="pt")["input_ids"].shape[1]
    padded = -(-length // 80) * 80
    inputs = tokenizer(text, return_tensors="pt", padding="max_length", padding_side="right", max_length=padded)
    input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]
    position_ids = torch.arange(padded)[None].masked_fill(attention_mask == 0, 1)
    with torch.no_grad():
        hidden = text_encoder_model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                    output_hidden_states=True, use_cache=False).hidden_states
    prompt_embeds = torch.cat([hidden[k] for k in QWEN3VL_OUT_LAYERS], dim=-1)
    txt_ids = torch.tensor([[0, 0, 0, l] for l in range(padded)], dtype=torch.float32)
    tiny.save_values("tiny_flux3_pipeline_input_ids", input_ids)

    grid = PIPELINE_SIZE // (2 ** (len(VAE["block_out_channels"]) - 1) * 2)
    channels = 4 * VAE["latent_channels"]
    generator = torch.Generator().manual_seed(2)
    latents = torch.randn(1, channels, grid, grid, generator=generator)
    tiny.save_values("tiny_flux3_pipeline_latents", latents)
    packed = latents.flatten(2).transpose(1, 2)
    img_ids = ids(grid, grid, 0.5)

    scheduler = FlowMatchEulerDiscreteScheduler(shift=6.93)
    scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / PIPELINE_STEPS, PIPELINE_STEPS))
    scheduler.set_begin_index(0)
    timesteps = scheduler.timesteps
    for i, t in enumerate(timesteps):
        next_t = timesteps[i + 1] if i + 1 < len(timesteps) else torch.zeros_like(t)
        with torch.no_grad():
            noise = transformer_model(hidden_states=packed, encoder_hidden_states=prompt_embeds, timestep=(t / 1000).reshape(1),
                                      img_ids=img_ids, txt_ids=txt_ids, target_timestep=(next_t / 1000).reshape(1), return_dict=False)[0]
        packed = scheduler.step(noise, t, packed, return_dict=False)[0]
        tiny.save_values(f"tiny_flux3_pipeline_step_{i}", packed)
    unpacked = packed.view(1, grid, grid, channels).permute(0, 3, 1, 2)
    image = (unpatchify_decode(vae_model, unpacked) / 2 + 0.5).clamp(0, 1)
    tiny.save_values("tiny_flux3_pipeline_image", image)


def upload(out):
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(REPO, exist_ok=True)
    commit = api.upload_folder(repo_id=REPO, folder_path=out, allow_patterns=["*.gguf", "*.safetensors", "README.md"],
                               commit_message="Tiny random FLUX.3 Klein transformer, Qwen3-VL text encoder and VAE")
    print(f"{REPO} @ {commit.oid}")


if __name__ == "__main__":
    command, folder = sys.argv[1], os.path.abspath(sys.argv[2])
    if command == "upload":
        upload(folder)
    else:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as f:
            f.write(README)
        pipeline(transformer(folder), text_encoder(folder), vae(folder))
