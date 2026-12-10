# Copyright (c) 2026 the nvfp4-stream authors
# SPDX-License-Identifier: Apache-2.0

"""Index a checkpoint: its model family, tensor byte ranges and routed experts.

It reads config files and safetensors headers.
"""

from __future__ import annotations

import glob
import json
import os
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path

DTYPE_SIZE = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

SOURCE_PARTS = ("weight", "weight_scale", "weight_scale_2", "input_scale")
NVFP4_SCALE_DENOM = 6.0 * 448.0


@dataclass(frozen=True)
class TensorLoc:
    """Locate one tensor payload inside a safetensors shard."""

    path: str
    start: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]
    name: str


def _language_config(language: dict) -> dict:
    """Return a vision-language checkpoint's llm_config as a nemotron_h config."""
    language = dict(language, model_type="nemotron_h")
    blocks = language.pop("block_configs", None)
    if blocks:
        # Nemotron 3.5 Bolt. The MoE sizes are those of the first MoE layer
        # until each layer gets its own.
        language.update(
            {
                key: value
                for key, value in next(
                    block for block in blocks if block["block_type"] == "moe"
                ).items()
                if key != "block_type"
            }
        )
    if language.get("time_step_limit"):
        # Transformers writes infinity as {"__float__": "Infinity"}.
        language["time_step_limit"] = [
            float(value["__float__"]) if isinstance(value, dict) else value
            for value in language["time_step_limit"]
        ]
    return language


def _dense_layers(config: dict) -> tuple[int, tuple[int, ...]]:
    """Count the layers of a model without routed experts."""
    return int(config["num_hidden_layers"]), ()


def _pattern_layers(config: dict) -> tuple[int, tuple[int, ...]]:
    """Read Nemotron-H's layer pattern; its MoE layers hold the routed experts."""
    pattern = config.get("hybrid_override_pattern") or config.get("layers_block_type")
    if not pattern:
        raise ValueError("config has no layer pattern")
    return len(pattern), tuple(
        i for i, kind in enumerate(pattern) if kind in ("E", "moe")
    )


def _all_moe_layers(config: dict) -> tuple[int, tuple[int, ...]]:
    """Count the layers of a model with routed experts in every layer."""
    if config.get("mlp_only_layers") or config.get("decoder_sparse_step", 1) != 1:
        raise ValueError("Qwen support requires routed experts in every layer")
    layers = int(config["num_hidden_layers"])
    return layers, tuple(range(layers))


def _bolt_layers(config: dict) -> tuple[int, tuple[int, ...]]:
    """Count the layers of Nemotron 3.5 Bolt, which lists a block per layer.

    Its IQ2_XXS experts differ in count and width from layer to layer and load
    with the rest of the model.
    """
    # ponytail: no expert streaming for Bolt; the language model is 22.4 GB.
    # Add an IQ2_XXS pool if a smaller machine has to run it.
    return len(config["block_configs"]), ()


def _qwen_metadata_key(prefix: str) -> str:
    """Name a Qwen tensor of MLX-LM's layout as the checkpoint's metadata does."""
    return prefix.replace(
        "language_model.model", "model.language_model", 1
    ).removeprefix("language_model.")


@dataclass(frozen=True)
class Family:
    """What differs between the model families the adapter runs."""

    # Returns the layer count and the layers that hold routed experts.
    layers: Callable[[dict], tuple[int, tuple[int, ...]]]
    # The key in config.json that holds the language model's config; "" is
    # config.json itself.
    config_key: str = ""
    # The checkpoint prefix of the language model's tensors. The index drops
    # the prefix and every tensor outside it.
    prefix: str = ""
    # MLX-LM builds the language model alone, from its config as nemotron_h.
    language_model: bool = False
    # A checkpoint may name no quantization algorithm.
    unquantized: bool = False
    # The projections of one routed expert.
    projections: tuple[str, ...] = ("up_proj", "down_proj")
    # The config key that holds the number of routed experts in a layer.
    experts_key: str = "n_routed_experts"
    # The checkpoint prefix of one routed expert projection.
    expert_key: str = "backbone.layers.{layer}.mixer.experts.{expert}.{projection}"
    # The attribute of an MLX-LM layer that holds its routed MLP.
    routed_mlp: str = "mixer"
    # Maps a tensor prefix of MLX-LM's layout to its quantization metadata key;
    # str leaves it as it is.
    metadata_key: Callable[[str], str] = str
    # The quantization metadata must name every NVFP4 layer.
    metadata_required: bool = False
    # --compile-model can compile the one-token decode step.
    compile_model: bool = False
    # Nemotron 3.5 Bolt: an imported model file runs its layers.
    bolt: bool = False


_DENSE = Family(layers=_dense_layers, unquantized=True)
_NEMOTRON_H = Family(layers=_pattern_layers, compile_model=True)
# A vision-language checkpoint (Nemotron 3.5 Super VL) holds a Nemotron-H
# language model. The adapter runs the language model.
_NEMOTRON_H_OMNI = replace(
    _NEMOTRON_H,
    config_key="llm_config",
    prefix="language_model.",
    language_model=True,
    compile_model=False,
)
# Nemotron 3.5 Bolt has a vision-language model type and lists a block per
# layer. Its tensors keep their prefix for the Bolt layout step.
_BOLT = replace(_NEMOTRON_H_OMNI, layers=_bolt_layers, prefix="", bolt=True)
FAMILIES = {
    "llama": _DENSE,
    "qwen2": _DENSE,
    "nemotron_h": _NEMOTRON_H,
    "nemotron_h_omni": _NEMOTRON_H_OMNI,
    "nemotron_h_nano_omni": _NEMOTRON_H_OMNI,
    "qwen3_5_moe": Family(
        layers=_all_moe_layers,
        config_key="text_config",
        projections=("gate_proj", "up_proj", "down_proj"),
        experts_key="num_experts",
        expert_key="model.language_model.layers.{layer}.mlp.experts.{expert}.{projection}",
        routed_mlp="mlp",
        metadata_key=_qwen_metadata_key,
        metadata_required=True,
    ),
}


class ModelOptIndex:
    """A checkpoint directory, read from its config and safetensors headers.

    Holds the model family, the byte range of every tensor of the language
    model and the layout of its routed experts. Raises on a checkpoint the
    adapter cannot run: unknown model type or quantization, missing shards,
    inconsistent expert tensors.
    """

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir).resolve()
        config_path = self.model_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"missing {config_path}")
        self.config = json.loads(config_path.read_text())
        self.model_type = self.config.get("model_type")
        if self.model_type not in FAMILIES:
            raise ValueError(f"unsupported model type: {self.model_type}")
        family = FAMILIES[self.model_type]
        if family.language_model and "block_configs" in (
            self.config.get(family.config_key) or {}
        ):
            family = _BOLT
        self.family = family
        self.bolt = family.bolt
        self.prefix = family.prefix
        hf_quant_path = self.model_dir / "hf_quant_config.json"
        hf_quant = (
            json.loads(hf_quant_path.read_text()) if hf_quant_path.is_file() else {}
        )
        self.quantized_layers = {
            key.removeprefix(self.prefix): value
            for key, value in hf_quant.get("quantization", {})
            .get("quantized_layers", {})
            .items()
        }
        self.quant_algo = (
            hf_quant.get("quantization", {}).get("quant_algo")
            or (self.config.get("quantization_config") or {}).get("quant_algo")
            or ""
        ).upper()
        if self.quant_algo not in {"NVFP4", "MIXED_PRECISION", "FP8"} and not (
            family.unquantized and not self.quant_algo
        ):
            raise ValueError(
                f"unsupported quantization algorithm: {self.quant_algo or 'none'}"
            )
        files = sorted(glob.glob(str(self.model_dir / "model*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no model*.safetensors under {self.model_dir}")
        shard_matches = [
            re.fullmatch(r"model-(\d+)-of-(\d+)\.safetensors", Path(name).name)
            for name in files
        ]
        if all(shard_matches):
            totals = {int(match.group(2)) for match in shard_matches}
            if len(totals) != 1:
                raise ValueError("checkpoint shard names disagree on shard count")
            expected = totals.pop()
            present = {int(match.group(1)) for match in shard_matches}
            missing = sorted(set(range(1, expected + 1)) - present)
            if missing:
                preview = ", ".join(str(item) for item in missing[:8])
                suffix = "..." if len(missing) > 8 else ""
                raise FileNotFoundError(
                    f"checkpoint incomplete: found {len(present)}/{expected} shards; "
                    f"missing {preview}{suffix}"
                )

        self.tensors: dict[str, TensorLoc] = {}
        for filename in files:
            self._read_header(filename)
        self.source_bytes = sum(tensor.nbytes for tensor in self.tensors.values())

        config = self.config[family.config_key] if family.config_key else self.config
        self.block_configs = config.get("block_configs")
        self.num_layers, self.moe_layers = family.layers(config)
        self.language_config = None
        if family.language_model:
            config = self.language_config = _language_config(config)
        self.projections = family.projections
        self.num_experts = int(config[family.experts_key]) if self.moe_layers else 0
        self.top_k = int(config["num_experts_per_tok"]) if self.moe_layers else 0
        self.expert_formats: dict[int, dict[str, str]] = {}
        self.expert_summary = self._validate_experts()

    def _read_header(self, filename: str) -> None:
        """Register one shard's absolute tensor ranges from its header."""
        file_size = os.path.getsize(filename)
        with open(filename, "rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                raise ValueError(f"truncated safetensors file: {filename}")
            (header_size,) = struct.unpack("<Q", raw)
            header = json.loads(handle.read(header_size))
        data_start = 8 + header_size
        for name, item in header.items():
            if name == "__metadata__" or not name.startswith(self.prefix):
                continue
            name = name.removeprefix(self.prefix)
            begin, end = item["data_offsets"]
            dtype = item["dtype"]
            shape = tuple(item["shape"])
            expected = prod(shape) * DTYPE_SIZE[dtype]
            if end - begin != expected or data_start + end > file_size:
                raise ValueError(f"invalid tensor range for {name} in {filename}")
            if name in self.tensors:
                raise ValueError(f"duplicate tensor {name}")
            self.tensors[name] = TensorLoc(
                filename, data_start + begin, end - begin, dtype, shape, name
            )

    def expert_prefix(self, layer: int, expert: int, projection: str) -> str:
        """Build the checkpoint prefix for one routed expert projection."""
        return self.family.expert_key.format(
            layer=layer, expert=expert, projection=projection
        )

    def nvfp4_format(self, prefix: str) -> str:
        """Return a projection's format from the quantization metadata.

        "nvfp4" has NVFP4 weights and an activation scale; "nvfp4_w4a16" has
        NVFP4 weights and 16-bit activations.
        """
        # The metadata names either each expert projection (Nemotron 3.5
        # Lightning) or the layer's experts as one entry.
        key = prefix
        if key not in self.quantized_layers and ".experts." in prefix:
            key = prefix.split(".experts.")[0] + ".experts"
        if self.family.metadata_required and key not in self.quantized_layers:
            raise ValueError(f"{prefix}: missing NVFP4 quantization metadata")
        algo = self.quantized_layers.get(key, {}).get("quant_algo", "NVFP4")
        if algo not in {"NVFP4", "W4A16_NVFP4"}:
            raise ValueError(f"{prefix}: unsupported NVFP4 algorithm: {algo}")
        return "nvfp4_w4a16" if algo == "W4A16_NVFP4" else "nvfp4"

    def expert_parts(
        self, layer: int, expert: int, projection: str
    ) -> dict[str, TensorLoc]:
        """Return indexed source parts for one routed expert projection."""
        prefix = self.expert_prefix(layer, expert, projection)
        return {
            part: self.tensors[f"{prefix}.{part}"]
            for part in SOURCE_PARTS
            if f"{prefix}.{part}" in self.tensors
        }

    def _expert_format(self, parts: dict[str, TensorLoc]) -> str:
        """Validate one projection and resolve its NVFP4 computation format."""
        if set(parts) - {"input_scale"} != set(SOURCE_PARTS) - {"input_scale"}:
            raise ValueError("incomplete NVFP4 expert tensor set")
        weight = parts["weight"]
        scales = parts["weight_scale"]
        if weight.dtype != "U8" or len(weight.shape) != 2:
            raise ValueError(f"{weight.name}: expected a packed U8 matrix")
        if scales.dtype not in ("F8_E4M3", "F8_E4M3FN", "U8"):
            raise ValueError(f"{scales.name}: expected E4M3 bytes, got {scales.dtype}")
        if len(scales.shape) != 2 or weight.shape != (
            scales.shape[0],
            scales.shape[1] * 8,
        ):
            raise ValueError(f"{weight.name}: weight/scale shapes disagree")
        for part in ("weight_scale_2", "input_scale"):
            scale = parts.get(part)
            if scale and (scale.dtype != "F32" or scale.nbytes != 4):
                raise ValueError(f"{scale.name}: expected one F32 scale")
        format = self.nvfp4_format(weight.name.removesuffix(".weight"))
        # Only a W4A16 export leaves the activation scale out.
        if "input_scale" not in parts and format != "nvfp4_w4a16":
            raise ValueError(f"{weight.name}: NVFP4 activations need input_scale")
        return format

    def expert_bytes(self, layer: int) -> int:
        """Count the checkpoint bytes of one routed expert of a layer.

        Expert 0 stands for all: the experts of a layer share one layout.
        """
        return sum(
            loc.nbytes
            for projection in self.projections
            for loc in self.expert_parts(layer, 0, projection).values()
        )

    def expert_slot_bytes(self, layer: int) -> int:
        """Count the bytes one routed expert of a layer takes in a cache slot."""
        return sum(
            loc.nbytes
            for projection in self.projections
            for part, loc in self.expert_parts(layer, 0, projection).items()
            if part != "input_scale"
        )

    def _validate_experts(self) -> dict[str, int]:
        """Validate every routed expert and summarize its storage requirements."""
        total = 0
        for layer in self.moe_layers:
            self.expert_formats[layer] = {}
            shapes = {}
            for projection in self.projections:
                parts = self.expert_parts(layer, 0, projection)
                format = self._expert_format(parts)
                self.expert_formats[layer][projection] = format
                weight = parts["weight"]
                shapes[projection] = (weight.shape[0], weight.shape[1] * 2)
                signature = {
                    part: (loc.dtype, loc.shape) for part, loc in parts.items()
                }
                for expert in range(self.num_experts):
                    prefix = self.expert_prefix(layer, expert, projection)
                    if f"{prefix}.bias" in self.tensors:
                        raise ValueError(f"{prefix}: expert bias is unsupported")
                    other = self.expert_parts(layer, expert, projection)
                    if {
                        part: (loc.dtype, loc.shape) for part, loc in other.items()
                    } != signature:
                        raise ValueError(f"{prefix}: expert tensor layouts differ")
            if shapes["up_proj"] != shapes["down_proj"][::-1]:
                raise ValueError(f"layer {layer}: expert projection shapes disagree")
            if "gate_proj" in shapes and shapes["gate_proj"] != shapes["up_proj"]:
                raise ValueError(f"layer {layer}: gate/up projection shapes disagree")
            total += self.expert_bytes(layer) * self.num_experts
        return {
            "layers": len(self.moe_layers),
            "experts_per_layer": self.num_experts,
            "top_k": self.top_k,
            "source_bytes": self.source_bytes,
            "routed_bytes": total,
            "bytes_per_slot_set": sum(
                self.expert_slot_bytes(layer) for layer in self.moe_layers
            ),
        }
