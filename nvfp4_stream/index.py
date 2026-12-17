# Copyright (c) 2026 the nvfp4-stream authors
# SPDX-License-Identifier: Apache-2.0

"""Index checkpoint topology and safetensors without reading tensor payloads."""

from __future__ import annotations

import glob
import json
import os
import re
import struct
from dataclasses import dataclass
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
    """Locate one tensor payload inside an unchanged safetensors shard."""
    path: str
    start: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]
    name: str


def _language_config(language: dict) -> dict:
    """Return a vision-language checkpoint's llm_config as MLX-LM's nemotron_h config."""
    language = dict(language, model_type="nemotron_h")
    if language.get("time_step_limit"):
        # Transformers writes infinity as {"__float__": "Infinity"}.
        language["time_step_limit"] = [
            float(value["__float__"]) if isinstance(value, dict) else value
            for value in language["time_step_limit"]
        ]
    return language


class ModelOptIndex:
    """Index byte ranges and routed-expert metadata without reading payloads."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir).resolve()
        config_path = self.model_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"missing {config_path}")
        self.config = json.loads(config_path.read_text())
        self.model_type = self.config.get("model_type")
        # A vision-language checkpoint (Nemotron 3.5 Super VL) holds a
        # Nemotron-H language model under this prefix. The adapter runs the
        # language model: the index drops the prefix and every tensor outside
        # it.
        omni = self.model_type in {"nemotron_h_omni", "nemotron_h_nano_omni"}
        self.prefix = "language_model." if omni else ""
        self.language_config = None
        if not omni and self.model_type not in {
            "llama", "qwen2", "nemotron_h", "qwen3_5_moe"
        }:
            raise ValueError(f"unsupported model type: {self.model_type}")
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
            self.model_type in {"llama", "qwen2"} and not self.quant_algo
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

        self.projections = ("up_proj", "down_proj")
        config = self.config
        if self.model_type == "qwen3_5_moe":
            config = self.config["text_config"]
            self.projections = ("gate_proj", "up_proj", "down_proj")
            self.num_layers = int(config["num_hidden_layers"])
            if config.get("mlp_only_layers") or config.get("decoder_sparse_step", 1) != 1:
                raise ValueError("Qwen support requires routed experts in every layer")
            self.moe_layers = tuple(range(self.num_layers))
        elif self.model_type in {"llama", "qwen2"}:
            self.num_layers = int(self.config["num_hidden_layers"])
            self.moe_layers = ()
        else:
            if omni:
                config = self.language_config = _language_config(
                    self.config["llm_config"]
                )
            pattern = config.get("hybrid_override_pattern") or config.get(
                "layers_block_type"
            )
            if not pattern:
                raise ValueError("config has no layer pattern")
            self.num_layers = len(pattern)
            self.moe_layers = tuple(
                i for i, kind in enumerate(pattern) if kind in ("E", "moe")
            )
        self.num_experts = (
            int(config["num_experts" if self.model_type == "qwen3_5_moe" else "n_routed_experts"])
            if self.moe_layers else 0
        )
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
        if self.model_type == "qwen3_5_moe":
            return f"model.language_model.layers.{layer}.mlp.experts.{expert}.{projection}"
        return f"backbone.layers.{layer}.mixer.experts.{expert}.{projection}"

    def nvfp4_format(self, prefix: str) -> str:
        """Resolve a projection's NVFP4 activation policy from checkpoint metadata."""
        # The metadata names either each expert projection (Nemotron 3.5
        # Lightning) or the layer's experts as one entry.
        key = prefix
        if key not in self.quantized_layers and ".experts." in prefix:
            key = prefix.split(".experts.")[0] + ".experts"
        if self.model_type == "qwen3_5_moe" and key not in self.quantized_layers:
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
            scales.shape[0], scales.shape[1] * 8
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
        """Count source bytes for one representative routed expert in a layer."""
        return sum(
            loc.nbytes
            for projection in self.projections
            for loc in self.expert_parts(layer, 0, projection).values()
        )

    def expert_slot_bytes(self, layer: int) -> int:
        """Count runtime slot bytes for one routed expert in a layer."""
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
                signature = {part: (loc.dtype, loc.shape) for part, loc in parts.items()}
                for expert in range(self.num_experts):
                    prefix = self.expert_prefix(layer, expert, projection)
                    if f"{prefix}.bias" in self.tensors:
                        raise ValueError(f"{prefix}: expert bias is unsupported")
                    other = self.expert_parts(layer, expert, projection)
                    if {part: (loc.dtype, loc.shape) for part, loc in other.items()} != signature:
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
