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

It reads the weights one tensor at a time, so the 4B model exports in little RAM. The output is float32:
AI Model Hub quantizes it to float16 or uint8 at import.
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


def _export(module, args, path, inputs, outputs, dynamic_axes, weights=None):
    """
    Exports `module` to `path`. With `weights`, the parameters of `module` are fake (see `to_fake`), and
    `weights(name)` gives each one as a float32 array while the file is written, one at a time.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # The TorchScript exporter bakes the split of text and image tokens into the graph; torch.export keeps it dynamic.
    if weights is None:
        program = torch.onnx.export(module, args, None, input_names=inputs, output_names=outputs, dynamic_axes=dynamic_axes,
                                    opset_version=18, dynamo=True)
        _add_layer_norm_biases(program.model)
        _remove_softmax_nan_guards(program.model)
        program.save(path, external_data=True)
    else:
        import onnx_ir as ir
        from onnxscript.optimizer import optimize_ir
        from onnxscript.rewriter import onnx_fusions

        # The optimizer cannot run on fake tensors: give it the lazy weights first. It would hold the folded
        # result of every node that reads a weight, like the transpose of each linear layer, in RAM: fold
        # those nodes into lazy tensors instead, then optimize again.
        program = torch.onnx.export(module, args, None, input_names=inputs, output_names=outputs, dynamic_axes=dynamic_axes,
                                    opset_version=18, dynamo=True, optimize=False)
        _apply_lazy_weights(program.model, weights)
        skip_lazy = lambda node: False if _reads_lazy(node) else None  # noqa: E731
        optimize_ir(program.model, should_fold=skip_lazy)
        while _fold_lazily(program.model):
            optimize_ir(program.model, should_fold=skip_lazy)
        # The rest of what torch's optimize does.
        onnx_fusions.fuse(program.model)
        _add_layer_norm_biases(program.model)
        _remove_softmax_nan_guards(program.model)
        # ir.save writes the external data one tensor at a time; ONNXProgram.save holds them all.
        ir.save(program.model, path, external_data=os.path.basename(path) + ".data")
        _log_memory(f"saved {path}")


def _apply_lazy_weights(model, weights):
    import numpy as np
    import onnx_ir as ir
    from torch._subclasses.fake_tensor import FakeTensor

    for name, value in model.graph.initializers.items():
        tensor = value.const_value
        if not isinstance(getattr(tensor, "raw", None), FakeTensor):
            continue  # a buffer or a constant of the trace, which has its value

        def load(name=name, dtype=tensor.dtype, shape=tuple(tensor.shape)):
            array = np.ascontiguousarray(weights(name), dtype=dtype.numpy())
            if array.shape != shape:
                raise ValueError(f"{name} is {array.shape} in the weights and {shape} in the graph")
            return ir.tensor(array, name=name)

        value.const_value = ir.LazyTensor(load, dtype=tensor.dtype, shape=tensor.shape, name=name)


def _reads_lazy(node):
    import onnx_ir as ir

    return any(v is not None and isinstance(v.const_value, ir.LazyTensor) for v in node.inputs)


def _fold_lazily(model):
    """
    Replaces each node whose inputs are all constants, one of them lazy, with a lazy initializer that runs
    the node when the file is written. Returns whether it folded one.
    """
    import numpy as np
    import onnx
    import onnx_ir as ir
    from onnx.reference import ReferenceEvaluator

    folded = False
    graph_outputs = set(model.graph.outputs)
    for node in list(model.graph):
        if node.domain not in ("", "ai.onnx") or len(node.outputs) != 1 or node.outputs[0] in graph_outputs:
            continue
        inputs = [v for v in node.inputs if v is not None]
        if not inputs or any(v.const_value is None for v in inputs) or not _reads_lazy(node):
            continue
        out = node.outputs[0]

        # Infer the output type without the data.
        proto = onnx.helper.make_node(node.op_type, [v.name for v in node.inputs if v is not None], [out.name],
                                      **{a.name: a.value for a in node.attributes.values()})
        infos = [onnx.helper.make_tensor_value_info(v.name, int(v.const_value.dtype), list(v.const_value.shape)) for v in inputs]
        opset = model.opset_imports.get("", 18)
        single = onnx.helper.make_model(onnx.helper.make_graph([proto], "fold", infos, [onnx.helper.make_empty_tensor_value_info(out.name)]),
                                        opset_imports=[onnx.helper.make_opsetid("", opset)])
        out_type = onnx.shape_inference.infer_shapes(single, strict_mode=True).graph.output[0].type.tensor_type
        dims = [d.dim_value if d.HasField("dim_value") else None for d in out_type.shape.dim]
        if not out_type.HasField("shape") or None in dims:
            continue
        # A fold must not make a weight larger, like an Expand would.
        if np.prod(dims, dtype=np.int64) > max(np.prod(v.const_value.shape, dtype=np.int64) for v in inputs):
            continue
        dtype = ir.DataType(out_type.elem_type)

        def run(single=single, inputs=inputs, name=out.name, dtype=dtype):
            feed = {v.name: v.const_value.numpy() for v in inputs}
            result = ReferenceEvaluator(single).run(None, feed)[0]
            return ir.tensor(np.ascontiguousarray(result, dtype=dtype.numpy()), name=name)

        name = out.name
        out.name = None
        value = ir.Value(name=name, shape=ir.Shape(dims), type=ir.TensorType(dtype),
                         const_value=ir.LazyTensor(run, dtype=dtype, shape=ir.Shape(dims), name=name))
        model.graph.register_initializer(value)
        ir.convenience.replace_all_uses_with(out, value)
        model.graph.remove(node, safe=True)
        folded = True
    return folded


def to_fake(model):
    """
    Replaces the parameters of `model` with fake float32 CPU tensors, which hold no data. Build `model` with
    `init_empty_weights(include_buffers=False)`, so that its buffers, like the rotary frequencies, which the
    safetensors files do not have, keep their values. Fake CPU tensors trace like real ones; meta tensors
    take other code paths, so the graph would differ from the export of the real model.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode

    mode = FakeTensorMode(allow_non_fake_inputs=True)
    for module in model.modules():
        for name, parameter in list(module._parameters.items()):
            if parameter is not None:
                with mode:
                    fake = torch.empty(parameter.shape, dtype=torch.float32, device="cpu")
                module._parameters[name] = torch.nn.Parameter(fake, requires_grad=False)
    return model


class SafetensorsWeights:
    """
    The weights in the safetensors files of one component folder, read one tensor at a time.
    The names in the graph start with `prefix`, the attribute of the export wrapper.
    """

    def __init__(self, folder, prefix=""):
        from safetensors import safe_open

        self.prefix = prefix
        self.files = {}
        for file in sorted(f for f in os.listdir(folder) if f.endswith(".safetensors")):
            handle = safe_open(os.path.join(folder, file), framework="pt")
            for key in handle.keys():
                self.files[key] = handle

    def __call__(self, name):
        key = name[len(self.prefix):] if name.startswith(self.prefix) else name
        if key not in self.files:
            raise KeyError(f"{name} is not in the safetensors files")
        return self.files[key].get_tensor(key).float().numpy()


def _log_memory(step):
    import psutil

    print(f"{step}: {psutil.Process().memory_info().rss / 1e9:.1f} GB of RAM", flush=True)


def _watch_memory(fraction=0.75):
    """Ends the process when it uses more than `fraction` of the RAM, so that an export cannot hang the machine."""
    import threading
    import time

    import psutil

    limit = psutil.virtual_memory().total * fraction
    process = psutil.Process()

    def watch():
        while True:
            if process.memory_info().rss > limit:
                print(f"Stopped: the export used more than {limit / 1e9:.0f} GB of RAM.", flush=True)
                os._exit(3)
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True).start()


def _remove_softmax_nan_guards(model):
    """
    torch.export writes the softmax of a masked attention as Where(IsNaN(p), 0, p), because a row whose keys
    are all masked with -inf would be NaN. The masks of transformers use the lowest float instead of -inf, so
    the guard is never true. It costs a bool and a float tensor of the size of the scores, and the attention
    slicing of Unity does not fuse it. Remove the guards when no constant of the graph is -inf.
    Returns the number of removed guards.
    """
    import numpy as np
    import onnx_ir as ir

    for value in model.graph.initializers.values():
        tensor = value.const_value
        if tensor is not None and not isinstance(tensor, ir.LazyTensor) and tensor.size <= 1024 and np.isneginf(tensor.numpy()).any():
            print(f"kept the NaN guards of the softmax: {value.name} is -inf", flush=True)
            return 0
    removed = 0
    for node in list(model.graph):
        if node.op_type != "Where":
            continue
        condition, zero, probabilities = node.inputs
        isnan, softmax = condition.producer(), probabilities.producer()
        if isnan is None or isnan.op_type != "IsNaN" or isnan.inputs[0] is not probabilities or softmax is None or softmax.op_type != "Softmax":
            continue
        zero = ir.convenience.get_const_tensor(zero)
        if zero is None or zero.numpy().any():
            continue
        ir.convenience.replace_all_uses_with(node.outputs[0], probabilities)
        model.graph.remove(node, safe=True)
        if not condition.uses():
            model.graph.remove(isnan, safe=True)
        removed += 1
    return removed


def _add_layer_norm_biases(model):
    """
    torch.export leaves out the bias of a LayerNormalization without one. The bias is optional in ONNX, but
    the importer of Unity Inference Engine 2.6 needs it, so give those nodes a zero bias.
    """
    import numpy as np
    import onnx_ir as ir

    biases = {}
    for node in model.graph:
        if node.op_type != "LayerNormalization" or (len(node.inputs) > 2 and node.inputs[2] is not None):
            continue
        scale = node.inputs[1]
        shape = tuple(scale.shape if scale.shape is not None else scale.const_value.shape)
        if not all(isinstance(d, int) for d in shape):
            raise ValueError(f"{node.name}: the scale shape {scale.shape} is not static")
        if shape not in biases:
            name = f"layer_norm_zero_bias_{'x'.join(map(str, shape))}"
            zeros = ir.tensor(np.zeros(shape, scale.dtype.numpy()), name=name)
            biases[shape] = ir.Value(name=name, shape=ir.Shape(shape), type=ir.TensorType(scale.dtype), const_value=zeros)
            model.graph.register_initializer(biases[shape])
        node.resize_inputs(3)
        node.replace_input_with(2, biases[shape])


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # A null is the default value, and leaving it out keeps the C# configs simple.
    data = {k: v for k, v in data.items() if v is not None and k != "_name_or_path" and not k.startswith("_use_default")}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


SEQ_LEN = 8


def export_text_encoder(text_encoder, out, text_encoder_out_layers=DEFAULT_OUT_LAYERS, weights=None):
    input_ids = torch.zeros(1, SEQ_LEN, dtype=torch.int64)
    attention_mask = torch.ones(1, SEQ_LEN, dtype=torch.int64)
    _export(TextEncoder(text_encoder, text_encoder_out_layers), (input_ids, attention_mask),
            os.path.join(out, "text_encoder", "model.onnx"), ["input_ids", "attention_mask"], ["prompt_embeds"],
            {"input_ids": {0: "batch", 1: "sequence"}, "attention_mask": {0: "batch", 1: "sequence"},
             "prompt_embeds": {0: "batch", 1: "sequence"}}, weights)
    _write_json(os.path.join(out, "text_encoder", "config.json"),
                text_encoder.config.to_dict() | {"architectures": [type(text_encoder).__name__]})


def export_transformer(transformer, out, weights=None):
    from diffusers import Flux2KleinPipeline

    config = transformer.config
    channels = config.in_channels
    hidden_states = torch.zeros(1, 4, channels)
    encoder_hidden_states = torch.zeros(1, SEQ_LEN, config.joint_attention_dim)
    timestep = torch.ones(1)
    img_ids = Flux2KleinPipeline._prepare_latent_ids(torch.zeros(1, channels, 2, 2))
    txt_ids = Flux2KleinPipeline._prepare_text_ids(encoder_hidden_states)
    _export(Transformer(transformer), (hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids),
            os.path.join(out, "transformer", "model.onnx"),
            ["hidden_states", "encoder_hidden_states", "timestep", "img_ids", "txt_ids"], ["out_sample"],
            {"hidden_states": {0: "batch", 1: "image_sequence"}, "encoder_hidden_states": {0: "batch", 1: "text_sequence"},
             "timestep": {0: "batch"}, "img_ids": {0: "batch", 1: "image_sequence"}, "txt_ids": {0: "batch", 1: "text_sequence"},
             "out_sample": {0: "batch", 1: "image_sequence"}}, weights)
    _write_json(os.path.join(out, "transformer", "config.json"), dict(config) | {"_class_name": "Flux2Transformer2DModel"})


def export_vae_decoder(vae, out, channels):
    """`channels` is the transformer's in_channels: the patchified latent channels."""
    latent_sample = torch.zeros(1, channels, 2, 2)
    _export(VaeDecoder(vae), (latent_sample,), os.path.join(out, "vae_decoder", "model.onnx"), ["latent_sample"], ["sample"],
            {"latent_sample": {0: "batch", 2: "height", 3: "width"}, "sample": {0: "batch", 2: "height", 3: "width"}})
    _write_json(os.path.join(out, "vae_decoder", "config.json"), dict(vae.config) | {"_class_name": "AutoencoderKLFlux2"})


def export_pipeline_files(out, is_distilled, scheduler_config, tokenizer_dir, text_encoder_out_layers=DEFAULT_OUT_LAYERS):
    """
    The pipeline config, the scheduler config and the tokenizer. `tokenizer_dir` holds the tokenizer.json and
    tokenizer_config.json to ship: transformers saves its own rewrite of them, so copy the original files unchanged.
    """
    _write_json(os.path.join(out, "model_index.json"), {
        "_class_name": "Flux2KleinPipeline", "_diffusers_version": diffusers.__version__,
        "is_distilled": bool(is_distilled), "text_encoder_out_layers": list(text_encoder_out_layers)})
    _write_json(os.path.join(out, "scheduler", "scheduler_config.json"), dict(scheduler_config) | {"_class_name": "FlowMatchEulerDiscreteScheduler"})
    os.makedirs(os.path.join(out, "tokenizer"), exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(os.path.join(tokenizer_dir, name), os.path.join(out, "tokenizer", name))


def export(pipe, out, tokenizer_dir, text_encoder_out_layers=DEFAULT_OUT_LAYERS):
    """Exports a loaded pipeline to `out`."""
    torch.set_grad_enabled(False)
    for component in pipe.components.values():
        if hasattr(component, "eval"):
            component.eval()
    export_text_encoder(pipe.text_encoder, out, text_encoder_out_layers)
    export_transformer(pipe.transformer, out)
    export_vae_decoder(pipe.vae, out, pipe.transformer.config.in_channels)
    export_pipeline_files(out, pipe.config.is_distilled, pipe.scheduler.config, tokenizer_dir, text_encoder_out_layers)


def main():
    """
    Exports the graphs from models with fake parameters, and reads the weights one tensor at a time
    while the files are written: the export needs little more RAM than the largest tensor.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--revision")
    args = parser.parse_args()

    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2Transformer2DModel
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, Qwen3ForCausalLM

    _watch_memory()
    root = args.model if os.path.isdir(args.model) else snapshot_download(args.model, revision=args.revision)
    torch.set_grad_enabled(False)
    with open(os.path.join(root, "model_index.json"), encoding="utf-8") as f:
        is_distilled = json.load(f).get("is_distilled", False)

    with init_empty_weights(include_buffers=False):
        text_encoder = Qwen3ForCausalLM(AutoConfig.from_pretrained(root, subfolder="text_encoder")).float().eval()
        transformer = Flux2Transformer2DModel.from_config(Flux2Transformer2DModel.load_config(root, subfolder="transformer")).float().eval()
    export_text_encoder(to_fake(text_encoder), args.out, weights=SafetensorsWeights(os.path.join(root, "text_encoder")))
    export_transformer(to_fake(transformer), args.out, weights=SafetensorsWeights(os.path.join(root, "transformer"), "transformer."))

    vae = AutoencoderKLFlux2.from_pretrained(root, subfolder="vae", torch_dtype=torch.float32).eval()
    export_vae_decoder(vae, args.out, transformer.config.in_channels)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(root, subfolder="scheduler")
    export_pipeline_files(args.out, is_distilled, scheduler.config, os.path.join(root, "tokenizer"))


if __name__ == "__main__":
    main()
