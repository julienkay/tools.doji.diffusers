"""
Exports a diffusers Flux2KleinPipeline to the ONNX layout the Unity Flux2KleinPipeline loads.

  model_index.json                 the pipeline config
  scheduler/scheduler_config.json
  tokenizer/tokenizer.json         the Qwen2 tokenizer (tokenizers format)
  tokenizer/tokenizer_config.json
  text_encoder/model.onnx          input_ids, attention_mask -> prompt_embeds
  text_encoder/config.json
  transformer/model.onnx           hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids -> out_sample
  transformer/config.json
  vae_decoder/model.onnx           latent_sample -> sample
  vae_decoder/config.json

The text encoder computes what the pipeline's `_get_qwen3_prompt_embeds` computes: it stacks the hidden
states of `text_encoder_out_layers` and runs no layer after the last of them.
The VAE decoder takes the patchified latents of the transformer (batch, 4 * latent_channels, h, w): it undoes
the batch norm of the latents and the patchify, then decodes, as the end of the pipeline's `__call__` does.

Usage (reference environment, see tools/tiny_pipelines/README.md):
  python flux2_onnx.py <diffusers repo or folder> <out_dir> [--revision <commit>]
"""
import argparse
import json
import os
import shutil

import diffusers
import torch

DEFAULT_OUT_LAYERS = (9, 18, 27)


class TextEncoder(torch.nn.Module):
    def __init__(self, text_encoder, layers):
        super().__init__()
        self.model = text_encoder.model
        self.layers = tuple(layers)
        # hidden_states[k] is the input of layer k, so layer max(layers) and the ones after it are not needed.
        # Keep layer max(layers): the model applies its final norm to the last hidden state only.
        self.model.layers = self.model.layers[: max(self.layers) + 1]

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        hidden = torch.stack([out.hidden_states[k] for k in self.layers], dim=1)
        batch, channels, length, dim = hidden.shape
        return hidden.permute(0, 2, 1, 3).reshape(batch, length, channels * dim)


class Transformer(torch.nn.Module):
    def __init__(self, transformer):
        super().__init__()
        self.transformer = transformer

    def forward(self, hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids):
        return self.transformer(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, timestep=timestep,
                                img_ids=img_ids, txt_ids=txt_ids, guidance=None, return_dict=False)[0]


class VaeDecoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, latent_sample):
        bn = self.vae.bn
        mean = bn.running_mean.view(1, -1, 1, 1)
        std = torch.sqrt(bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps)
        latents = latent_sample * std + mean
        # Flux2KleinPipeline._unpatchify_latents
        batch, channels, height, width = latents.shape
        latents = latents.reshape(batch, channels // 4, 2, 2, height, width).permute(0, 1, 4, 2, 5, 3)
        latents = latents.reshape(batch, channels // 4, height * 2, width * 2)
        return self.vae.decode(latents, return_dict=False)[0]


def _export(module, args, path, inputs, outputs, dynamic_axes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # The TorchScript exporter bakes the split of text and image tokens into the graph; torch.export keeps it dynamic.
    torch.onnx.export(module, args, path, input_names=inputs, output_names=outputs, dynamic_axes=dynamic_axes,
                      opset_version=18, dynamo=True, external_data=True)
    _add_layer_norm_biases(path)


def _add_layer_norm_biases(path):
    """
    torch.export leaves out the bias of a LayerNormalization without one. The bias is optional in ONNX, but
    the importer of Unity Inference Engine 2.6 needs it, so give those nodes a zero bias. Only the graph is
    rewritten: the weights stay in their external data file.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    dims = {i.name: tuple(i.dims) for i in graph.initializer}
    biases = {}
    for node in graph.node:
        if node.op_type == "LayerNormalization" and len(node.input) < 3:
            shape = dims[node.input[1]]
            if shape not in biases:
                biases[shape] = f"layer_norm_zero_bias_{'x'.join(map(str, shape))}"
                graph.initializer.append(numpy_helper.from_array(np.zeros(shape, np.float32), biases[shape]))
            node.input.append(biases[shape])
    if biases:
        onnx.save(model, path)


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # A null is the default value, and leaving it out keeps the C# configs simple.
    data = {k: v for k, v in data.items() if v is not None and k != "_name_or_path" and not k.startswith("_use_default")}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def export(pipe, out, tokenizer_dir, text_encoder_out_layers=DEFAULT_OUT_LAYERS):
    """
    Exports `pipe` to `out`. `tokenizer_dir` holds the tokenizer.json and tokenizer_config.json to ship:
    transformers saves its own rewrite of them, so copy the original files unchanged.
    """
    torch.set_grad_enabled(False)
    for component in pipe.components.values():
        if hasattr(component, "eval"):
            component.eval()

    seq_len = 8
    input_ids = torch.zeros(1, seq_len, dtype=torch.int64)
    attention_mask = torch.ones(1, seq_len, dtype=torch.int64)
    _export(TextEncoder(pipe.text_encoder, text_encoder_out_layers), (input_ids, attention_mask),
            os.path.join(out, "text_encoder", "model.onnx"), ["input_ids", "attention_mask"], ["prompt_embeds"],
            {"input_ids": {0: "batch", 1: "sequence"}, "attention_mask": {0: "batch", 1: "sequence"},
             "prompt_embeds": {0: "batch", 1: "sequence"}})

    config = pipe.transformer.config
    channels = config.in_channels
    hidden_states = torch.zeros(1, 4, channels)
    encoder_hidden_states = torch.zeros(1, seq_len, config.joint_attention_dim)
    timestep = torch.ones(1)
    img_ids = pipe._prepare_latent_ids(torch.zeros(1, channels, 2, 2))
    txt_ids = pipe._prepare_text_ids(encoder_hidden_states)
    _export(Transformer(pipe.transformer), (hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids),
            os.path.join(out, "transformer", "model.onnx"),
            ["hidden_states", "encoder_hidden_states", "timestep", "img_ids", "txt_ids"], ["out_sample"],
            {"hidden_states": {0: "batch", 1: "image_sequence"}, "encoder_hidden_states": {0: "batch", 1: "text_sequence"},
             "timestep": {0: "batch"}, "img_ids": {0: "batch", 1: "image_sequence"}, "txt_ids": {0: "batch", 1: "text_sequence"},
             "out_sample": {0: "batch", 1: "image_sequence"}})

    latent_sample = torch.zeros(1, channels, 2, 2)
    _export(VaeDecoder(pipe.vae), (latent_sample,), os.path.join(out, "vae_decoder", "model.onnx"), ["latent_sample"], ["sample"],
            {"latent_sample": {0: "batch", 2: "height", 3: "width"}, "sample": {0: "batch", 2: "height", 3: "width"}})

    _write_json(os.path.join(out, "model_index.json"), {
        "_class_name": "Flux2KleinPipeline", "_diffusers_version": diffusers.__version__,
        "is_distilled": bool(pipe.config.is_distilled), "text_encoder_out_layers": list(text_encoder_out_layers)})
    _write_json(os.path.join(out, "scheduler", "scheduler_config.json"), dict(pipe.scheduler.config) | {"_class_name": "FlowMatchEulerDiscreteScheduler"})
    _write_json(os.path.join(out, "text_encoder", "config.json"),
                pipe.text_encoder.config.to_dict() | {"architectures": [type(pipe.text_encoder).__name__]})
    _write_json(os.path.join(out, "transformer", "config.json"), dict(pipe.transformer.config) | {"_class_name": "Flux2Transformer2DModel"})
    _write_json(os.path.join(out, "vae_decoder", "config.json"), dict(pipe.vae.config) | {"_class_name": "AutoencoderKLFlux2"})
    for name in ("tokenizer.json", "tokenizer_config.json"):
        os.makedirs(os.path.join(out, "tokenizer"), exist_ok=True)
        shutil.copy(os.path.join(tokenizer_dir, name), os.path.join(out, "tokenizer", name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--revision")
    args = parser.parse_args()

    from diffusers import Flux2KleinPipeline
    from huggingface_hub import snapshot_download

    root = args.model if os.path.isdir(args.model) else snapshot_download(args.model, revision=args.revision)
    pipe = Flux2KleinPipeline.from_pretrained(root, torch_dtype=torch.float32)
    export(pipe, args.out, os.path.join(root, "tokenizer"))


if __name__ == "__main__":
    main()
