# Copyright (c) 2026 the nvfp4-stream authors
# SPDX-License-Identifier: Apache-2.0

"""Load a checkpoint into an MLX-LM model and serve its routed experts from a cache."""

from __future__ import annotations

import contextlib
import os
import threading
from collections import OrderedDict
from typing import NamedTuple

import numpy as np

from .index import NVFP4_SCALE_DENOM, ModelOptIndex
from .reader import ExpertReader

_SANITIZER_LOCK = threading.Lock()
_RESIDENT_RESERVE_BYTES = 4 << 30


def select_expert_mode(
    requested: str, source_bytes: int, memory_bytes: int | None = None
) -> str:
    """Resolve the expert mode: "resident" (all experts in memory) or "stream".

    "auto" is resident when the checkpoint fits in 75% of physical memory
    minus 4 GiB, and stream otherwise.
    """
    if requested not in ("auto", "resident", "stream"):
        raise ValueError(f"invalid expert mode: {requested}")
    if requested != "auto":
        return requested
    if memory_bytes is None:
        memory_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    resident_cap = memory_bytes * 3 // 4 - _RESIDENT_RESERVE_BYTES
    return "resident" if source_bytes <= resident_cap else "stream"


class ExpertPlan(NamedTuple):
    """How a checkpoint's routed experts are held, and the prompt chunk that fits."""

    mode: str
    slots: int
    prefill_chunk: int


def expert_plan(
    index: ModelOptIndex,
    expert_mode: str = "auto",
    expert_budget_gib: float = 8.0,
    resident_chunk: int = 2048,
) -> ExpertPlan:
    """Resolve the expert mode, the cache slots per MoE layer and the prompt chunk.

    ``resident_chunk`` is the default prompt chunk of a model that is whole in
    memory. A streamed model's chunk selects no more experts than one layer's
    cache holds.
    """
    mode = select_expert_mode(
        expert_mode if index.moe_layers else "resident", index.source_bytes
    )
    if mode == "resident":
        return ExpertPlan(mode, index.num_experts, resident_chunk)
    bytes_per_slot_set = index.expert_summary["bytes_per_slot_set"]
    slots = min(
        index.num_experts, int(expert_budget_gib * (1 << 30)) // bytes_per_slot_set
    )
    if slots < index.top_k:
        minimum = index.top_k * bytes_per_slot_set / (1 << 30)
        raise ValueError(
            f"expert budget gives {slots} slots/layer; top-k needs {index.top_k}. "
            f"Use at least {minimum:.2f} GiB"
        )
    return ExpertPlan(mode, slots, max(1, slots // index.top_k))


class ExpertPool:
    """Cache one MoE layer's experts in fixed slots.

    A full pool evicts its least recently used expert. A resident pool has
    one slot per expert and never evicts.
    """

    def __init__(
        self,
        index: ModelOptIndex,
        reader: ExpertReader,
        layer: int,
        slots: int,
        expert_stats: bool = False,
    ):
        import mlx.core as mx

        self.index = index
        self.reader = reader
        self.layer = layer
        self.formats = index.expert_formats[layer]
        self.slots = slots
        self.id_to_slot: OrderedDict[int, int] = OrderedDict()
        self.free = list(range(slots - 1, -1, -1))
        self.slot_table = np.full(index.num_experts, -1, dtype=np.int32)
        self.fully_resident = False
        self.expert_stats = expert_stats
        self.hits = self.misses = self.evictions = 0
        self.cold_misses = self.capacity_misses = 0
        # Hits, misses, evictions and bytes read by the single-token steps.
        self.generation = np.zeros(4, dtype=np.int64)
        self._run_accessed_experts: set[int] = set()
        self._seen_experts: set[int] = set()
        self.input_global_scales: dict[str, np.float32] = {}
        self.input_global_scale_arrays = {}

        self.tensors = {}
        for projection in self.index.projections:
            parts = index.expert_parts(layer, 0, projection)
            weight_shape = parts["weight"].shape
            weight_shape = weight_shape[:-1] + (weight_shape[-1] // 4,)
            self.tensors[projection] = {
                "weight": mx.zeros((slots,) + weight_shape, dtype=mx.uint32),
                "scales": mx.zeros(
                    (slots,) + parts["weight_scale"].shape, dtype=mx.uint8
                ),
                "global_scale": mx.ones((slots,), dtype=mx.float32),
            }

    def reset_stats(self) -> None:
        """Reset the per-run counters."""
        self.hits = self.misses = self.evictions = 0
        self.cold_misses = self.capacity_misses = 0
        self.generation[:] = 0
        self._run_accessed_experts.clear()

    def evaluate(self) -> None:
        """Materialize all MLX slot tensors and NVFP4 input-scale scalars."""
        import mlx.core as mx

        tensors = [
            tensor for parts in self.tensors.values() for tensor in parts.values()
        ]
        tensors.extend(self.input_global_scale_arrays.values())
        mx.eval(tensors)

    def _record_input_scale(self, projection: str, value: np.float32) -> None:
        """Record one shared NVFP4 activation scale for a projection."""
        import mlx.core as mx

        if self.formats[projection] == "nvfp4_w4a16":
            return
        previous = self.input_global_scales.get(projection)
        if previous is not None and previous.tobytes() != value.tobytes():
            raise ValueError(
                f"layer {self.layer} {projection}: experts have different input_scale"
            )
        if previous is None:
            self.input_global_scales[projection] = value
            self.input_global_scale_arrays[projection] = mx.array(value, mx.float32)

    def _allocate(self, expert: int, protected: set[int]) -> int:
        """Assign an expert to a free or oldest unprotected LRU slot."""
        if self.free:
            slot = self.free.pop()
        else:
            victim = next(
                (item for item in self.id_to_slot if item not in protected), None
            )
            if victim is None:
                raise RuntimeError("expert pool has no evictable slot")
            slot = self.id_to_slot.pop(victim)
            self.slot_table[victim] = -1
            self.evictions += 1
        self.id_to_slot[expert] = slot
        self.slot_table[expert] = slot
        return slot

    def _counters(self) -> np.ndarray:
        """Return the hits, misses, evictions and bytes read so far."""
        return np.array(
            [self.hits, self.misses, self.evictions, self.reader.bytes_read],
            dtype=np.int64,
        )

    def ensure(self, experts: list[int], generation: bool = False) -> None:
        """Ensure requested experts occupy materialized cache slots.

        ``generation`` marks a single-token step. MLX-LM runs one per generated
        token, so those counters are exact per generated token.
        """
        before = self._counters()
        self._ensure(experts)
        if generation:
            self.generation += self._counters() - before

    def _ensure(self, experts: list[int]) -> None:
        """Load the requested experts that are not in a slot, evicting as needed."""
        if self.expert_stats:
            self._run_accessed_experts.update(experts)
        wanted = set(experts)
        missing = []
        for expert in experts:
            if expert in self.id_to_slot:
                self.id_to_slot.move_to_end(expert)
                self.hits += 1
            else:
                self.misses += 1
                if self.expert_stats:
                    if expert in self._seen_experts:
                        self.capacity_misses += 1
                    else:
                        self.cold_misses += 1
                        self._seen_experts.add(expert)
                self._allocate(expert, wanted)
                missing.append(expert)
        if not missing:
            return

        rows = self.reader.read_experts(self.layer, missing)
        for expert in missing:
            slot = self.id_to_slot[expert]
            for projection in self.index.projections:
                row = rows[expert][projection]
                self._record_input_scale(
                    projection,
                    row["input_global_scale"],
                )
                for part in self.tensors[projection]:
                    self.tensors[projection][part][slot] = row[part]
        self.evaluate()

    def preload_all(self) -> None:
        """Load every expert of the layer, expert i into slot i."""
        import mlx.core as mx

        if self.slots != self.index.num_experts:
            raise ValueError("resident expert pool needs one slot per expert")
        experts = list(range(self.index.num_experts))
        rows = self.reader.read_experts(self.layer, experts)
        for projection in self.index.projections:
            for expert in experts:
                self._record_input_scale(
                    projection, rows[expert][projection]["input_global_scale"]
                )
            for part in self.tensors[projection]:
                self.tensors[projection][part] = mx.stack(
                    [rows[expert][projection][part] for expert in experts]
                )
        self.id_to_slot = OrderedDict((expert, expert) for expert in experts)
        self.free.clear()
        self.slot_table = np.arange(self.index.num_experts, dtype=np.int32)
        self.fully_resident = True
        self.evaluate()

    def remap(self, indices: np.ndarray) -> np.ndarray:
        """Map host router expert IDs to current unsigned cache-slot IDs."""
        mapped = self.slot_table[indices]
        if (mapped < 0).any():
            raise RuntimeError(f"layer {self.layer}: selected expert is not resident")
        return mapped.astype(np.uint32, copy=False)


def _nvfp4_qmm(value, tensors, input_global_scale, indices):
    """Apply optional activation rounding and selected NVFP4 weight projection."""
    import mlx.core as mx

    output_dtype = value.dtype
    if input_global_scale is not None:
        qvalue, value_scales = mx.quantize(
            value,
            group_size=16,
            bits=4,
            mode="nvfp4",
            global_scale=input_global_scale,
        )
        value = mx.dequantize(
            qvalue,
            value_scales,
            group_size=16,
            bits=4,
            mode="nvfp4",
            global_scale=input_global_scale,
            dtype=value.dtype,
        )
    # On the GPU gather_qmm applies each expert's scale. On the CPU the scale
    # multiplies the result below.
    kwargs = (
        {"global_scale": tensors["global_scale"]}
        if mx.default_device() == mx.gpu
        else {}
    )
    value = mx.gather_qmm(
        value,
        tensors["weight"],
        tensors["scales"],
        None,
        rhs_indices=indices,
        transpose=True,
        group_size=16,
        bits=4,
        mode="nvfp4",
        sorted_indices=False,
        **kwargs,
    )
    if not kwargs:
        scale = tensors["global_scale"][indices] / NVFP4_SCALE_DENOM
        value = (value * mx.expand_dims(scale, (-1, -2))).astype(output_dtype)
    return value


def routed_mlp(index: ModelOptIndex, model, layer: int):
    """Locate one model layer's routed MLP."""
    return getattr(model.layers[layer], index.family.routed_mlp)


def _expert_module(pool: ExpertPool, round_activations: bool = False):
    """Build a routed MLP that reads weights from one expert pool."""
    import mlx.core as mx
    import mlx.nn as nn

    class ExpertSwitchMLP(nn.Module):
        """Run one MoE routed MLP from an expert pool."""

        def _forward(self, x, slot_indices):
            """Compute the routed ReLU2 or SwiGLU MLP by slot ID."""
            x = mx.expand_dims(x, (-2, -3))

            def qmm(value, projection):
                """Apply one projection of the selected experts."""
                return _nvfp4_qmm(
                    value,
                    pool.tensors[projection],
                    pool.input_global_scale_arrays.get(projection)
                    if round_activations
                    else None,
                    slot_indices,
                )

            up = qmm(x, "up_proj")
            hidden = (
                nn.silu(qmm(x, "gate_proj")) * up
                if "gate_proj" in pool.tensors
                else nn.relu2(up)
            )
            return qmm(hidden, "down_proj").squeeze(-2)

        def __call__(self, x, indices):
            """Run the routed MLP for the experts the router selected.

            A streamed pool first loads the selected experts it does not
            hold. A prompt chunk that selects more experts than the pool
            has slots runs one token at a time.
            """
            if pool.fully_resident:
                return self._forward(x, indices.astype(mx.uint32))
            host = np.asarray(indices)
            selected = np.unique(host).size
            if selected <= pool.slots:
                wanted = list(dict.fromkeys(int(i) for i in host.flat))
                pool.ensure(wanted, generation=host.shape[:-1] == (1, 1))
                mapped = mx.array(pool.remap(host), dtype=mx.uint32)
                return self._forward(x, mapped)
            if host.ndim != 3 or host.shape[0] != 1:
                raise RuntimeError("oversized expert set only supports batch size 1")
            pieces = []
            for i in range(host.shape[1]):
                piece_host = host[:, i : i + 1]
                wanted = list(dict.fromkeys(int(j) for j in piece_host.flat))
                pool.ensure(wanted)
                mapped = mx.array(pool.remap(piece_host), dtype=mx.uint32)
                piece = self._forward(x[:, i : i + 1], mapped)
                # Materialize before a later token can replace its expert slots.
                mx.eval(piece)
                pieces.append(piece)
            return mx.concatenate(pieces, axis=1)

    return ExpertSwitchMLP()


def _static_nvfp4_module(
    weight_shape, scale_shape, bias: bool, round_activations=False
):
    """Build a one-entry resident NVFP4 linear for a non-routed weight."""
    import mlx.core as mx
    import mlx.nn as nn

    class StaticNVFP4Linear(nn.Module):
        """Represent one static NVFP4 projection as a one-entry bank."""

        def __init__(self):
            super().__init__()
            self.weight = mx.zeros((1,) + tuple(weight_shape), dtype=mx.uint32)
            self.scales = mx.zeros((1,) + tuple(scale_shape), dtype=mx.uint8)
            self.global_scale = mx.ones((1,), dtype=mx.float32)
            self._round_activations = round_activations
            if round_activations:
                self.input_global_scale = mx.ones((), dtype=mx.float32)
            if bias:
                self.bias = mx.zeros((weight_shape[0],))

        def __call__(self, x):
            """Apply the sole NVFP4 bank entry at every input position."""
            indices = mx.zeros(x.shape[:-1] + (1,), dtype=mx.uint32)
            x = mx.expand_dims(x, (-2, -3))
            x = (
                _nvfp4_qmm(
                    x,
                    {
                        "weight": self.weight,
                        "scales": self.scales,
                        "global_scale": self.global_scale,
                    },
                    self.input_global_scale if self._round_activations else None,
                    indices,
                )
                .squeeze(-2)
                .squeeze(-2)
            )
            if "bias" in self:
                x = x + self.bias
            return x

    return StaticNVFP4Linear()


def _static_fp8_module(weight_shape, bias: bool):
    """Build a linear that runs FP8 weights with MLX's mxfp8 kernel."""
    import mlx.core as mx
    import mlx.nn as nn

    out_dims, in_dims = weight_shape

    class StaticFP8Linear(nn.Module):
        """Run E4M3 weights with the tensor scale on the output.

        ModelOpt FP8 is E4M3 bytes and one float scale per tensor. MLX's mxfp8
        kernel takes E4M3 bytes and a power-of-two scale per 32 values, so the
        group scales are all 2^0 and the tensor scale multiplies the result.
        """

        def __init__(self):
            super().__init__()
            self.weight = mx.zeros((out_dims, in_dims // 4), dtype=mx.uint32)
            self.scales = mx.zeros((out_dims, in_dims // 32), dtype=mx.uint8)
            self.output_scale = mx.ones((), dtype=mx.float32)
            if bias:
                self.bias = mx.zeros((out_dims,))

        def __call__(self, x):
            """Multiply by the FP8 weight, then apply the tensor scale and the bias."""
            y = mx.quantized_matmul(
                x,
                self.weight,
                scales=self.scales,
                transpose=True,
                group_size=32,
                bits=8,
                mode="mxfp8",
            )
            y = (y * self.output_scale).astype(y.dtype)
            if "bias" in self:
                y = y + self.bias
            return y

    return StaticFP8Linear()


def _static_q8_module(out_dims: int, in_dims: int):
    """Build a linear that runs GGUF Q8_0 weights on MLX's 8-bit kernel."""
    import mlx.core as mx
    import mlx.nn as nn

    class StaticQ8Linear(nn.Module):
        """Run Q8_0 weights packed.

        Q8_0 is w = d * q with q a signed byte and one d per 32 weights. MLX's
        8-bit kernel computes w = scale * u + bias with u an unsigned byte, so
        u = q + 128, scale = d and bias = -128 * d give the same weights.
        """
        def __init__(self):
            super().__init__()
            self.weight = mx.zeros((out_dims, in_dims // 4), dtype=mx.uint32)
            self.scales = mx.zeros((out_dims, in_dims // 32), dtype=mx.float32)
            self.biases = mx.zeros((out_dims, in_dims // 32), dtype=mx.float32)

        def __call__(self, x):
            """Multiply by the packed Q8_0 weight."""
            return mx.quantized_matmul(
                x,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=32,
                bits=8,
            ).astype(x.dtype)

    return StaticQ8Linear()


def _resident_sanitizer(
    index: ModelOptIndex,
    pools: dict[int, ExpertPool],
    base_sanitize,
    round_activations: bool = False,
    fp8_kernels: bool = True,
):
    """Build the sanitize function the model class uses while a checkpoint loads."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten

    def sanitize(model, weights):
        """Install the adapter's quantized modules and return the weights in their layout."""
        # FP8 tensors expanded to BF16 although FP8 kernels are on: (name, weights).
        index.fp8_dequantized = []
        if index.prefix:
            # The language model of a vision-language checkpoint. The vision
            # tensors stay on disk.
            weights = {
                key.removeprefix(index.prefix): value
                for key, value in weights.items()
                if key.startswith(index.prefix)
            }
        # Routed experts come from the pool. MLX-LM's sanitizer does the
        # layout work: key names, conv axes.
        weights = base_sanitize(
            model,
            {key: value for key, value in weights.items() if ".experts." not in key},
        )
        for layer, pool in pools.items():
            routed_mlp(index, model, layer).switch_mlp = _expert_module(
                pool, round_activations
            )

        # The authoritative Nemotron implementation routes in FP32. Keeping a
        # BF16 gate matmul can change the 22 selected experts out of 512.
        # Bolt's fused MoE kernel reads the router weights as BF16.
        for key in weights:
            if key.endswith(".mixer.gate.weight") and not index.bolt:
                weights[key] = weights[key].astype(mx.float32)

        replacements = []
        for static_scale2 in [
            key for key in weights if key.endswith(".weight_scale_2")
        ]:
            static_prefix = static_scale2[: -len(".weight_scale_2")]
            weight_key = f"{static_prefix}.weight"
            scale_key = f"{static_prefix}.weight_scale"
            input_key = f"{static_prefix}.input_scale"
            rounding = round_activations and (
                index.nvfp4_format(index.family.metadata_key(static_prefix)) == "nvfp4"
            )
            weight = weights.pop(weight_key).view(mx.uint32)
            scales = weights.pop(scale_key).view(mx.uint8)
            replacements.append(
                (
                    static_prefix,
                    _static_nvfp4_module(
                        weight.shape,
                        scales.shape,
                        f"{static_prefix}.bias" in weights,
                        rounding,
                    ),
                )
            )
            weights[weight_key] = mx.expand_dims(weight, 0)
            weights[f"{static_prefix}.scales"] = mx.expand_dims(scales, 0)
            weights[f"{static_prefix}.global_scale"] = (
                weights.pop(static_scale2).astype(mx.float32).reshape((1,))
                * NVFP4_SCALE_DENOM
            )
            input_scale = weights.pop(input_key, None)
            if rounding and input_scale is None:
                raise ValueError(f"{static_prefix}: no input_scale to round with")
            if rounding:
                weights[f"{static_prefix}.input_global_scale"] = (
                    input_scale.astype(mx.float32).reshape(()) * NVFP4_SCALE_DENOM
                )
        linears = (
            {
                path
                for path, module in tree_flatten(
                    model.leaf_modules(), is_leaf=nn.Module.is_module
                )
                if isinstance(module, nn.Linear)
            }
            if fp8_kernels
            else set()
        )
        for key in list(weights):
            if not key.endswith(".weight"):
                continue
            prefix = key[: -len(".weight")]
            scale_key = f"{prefix}.weight_scale"
            if scale_key not in weights:
                continue
            weight, scale = weights[key], weights[scale_key].astype(mx.float32)
            if (
                prefix in linears
                and weight.dtype == mx.uint8
                and weight.ndim == 2
                and weight.shape[1] % 32 == 0
                and scale.size == 1
            ):
                # FP8 runs on the mxfp8 kernel.
                replacements.append(
                    (
                        prefix,
                        _static_fp8_module(weight.shape, f"{prefix}.bias" in weights),
                    )
                )
                weights[key] = weight.view(mx.uint32)
                # E8M0 127 is 2^0: the group scales leave the E4M3 values as
                # they are, and the tensor scale is applied to the output.
                weights[f"{prefix}.scales"] = mx.full(
                    (weight.shape[0], weight.shape[1] // 32), 127, dtype=mx.uint8
                )
                weights[f"{prefix}.output_scale"] = scale.reshape(())
            else:
                if fp8_kernels:
                    index.fp8_dequantized.append((key, weight.size))
                weights[key] = (
                    mx.from_fp8(weight, dtype=mx.float32) * scale
                ).astype(mx.bfloat16)
        if replacements:
            model.update_modules(tree_unflatten(replacements))

        return {
            key: value
            for key, value in weights.items()
            if not key.endswith(
                (
                    ".input_scale",
                    ".weight_scale",
                    ".weight_scale_2",
                    ".k_scale",
                    ".v_scale",
                )
            )
        }

    return sanitize


def import_model_file(path):
    """Import a model file from outside this package, as it is."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("nvfp4_stream_model_file", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bolt_block(block, bolt):
    """Wrap a Nemotron-H block so one-token steps run on the imported kernels."""
    import mlx.core as mx
    import mlx.nn as nn

    class BoltBlock(nn.Module):
        """A MoE or Mamba block with a fused one-token step.

        A step of one token of one sequence calls the imported file's
        ``moe_decode`` or ``mamba_decode``, which run the block (after its
        norm, through the residual) in a few Metal kernels. Every other call
        is MLX-LM's block.
        """
        def __init__(self):
            super().__init__()
            self.norm = block.norm
            self.mixer = block.mixer
            self.block_type = block.block_type
            self._moe = mx.compile(
                lambda x: bolt.moe_decode(self.mixer, x, self.norm(x))
            )
            self._mamba = mx.compile(
                lambda x, conv, ssm: bolt.mamba_decode(
                    self.mixer, x, self.norm(x), conv, ssm
                )
            )

        def __call__(self, x, mask=None, cache=None):
            """Run a one-token step on the fused kernel, every other call on MLX-LM's block."""
            if x.shape[:2] == (1, 1) and mask is None:
                if self.block_type == "E":
                    return self._moe(x)
                if (
                    cache is not None
                    and cache[0] is not None
                    and cache[1] is not None
                    and cache.lengths is None
                ):
                    y, cache[0], cache[1] = self._mamba(x, cache[0], cache[1])
                    cache.advance(1)
                    return y
            # MLX-LM's block is held by this closure, not as a submodule, so
            # the model tree lists its weights once.
            return block(x, mask=mask, cache=cache)

    return BoltBlock()


def _bolt_layout(index: ModelOptIndex, bolt):
    """Give MLX-LM's Nemotron-H model the layers and tensors of Nemotron 3.5 Bolt.

    ``bolt`` is txgsync's nemotron_bolt.py, imported as it is. Its IQ2_XXS
    layers and their Metal kernels run the experts, and its fused kernels run
    the one-token step of the MoE and Mamba blocks; this function only puts
    them where MLX-LM's model has dense layers. Q8_0 weights run on MLX's
    8-bit kernel. The NVFP4 Mamba projections use the imported NVFP4 layer,
    whose tensors the fused Mamba kernels read.
    """
    from dataclasses import replace

    import mlx.core as mx
    from mlx_lm.models.nemotron_h.layers import NemotronHMoE

    def q8(weights, prefix, parent, name):
        """Replace a Q8_0 linear with StaticQ8Linear and lay its tensors out for it."""
        # A Q8_0 block is 34 bytes: an fp16 d, then 32 signed bytes.
        blocks = weights.pop(f"{prefix}.weight")
        out_dims, groups, _ = blocks.shape
        setattr(parent, name, _static_q8_module(out_dims, groups * 32))
        d = blocks[..., :2].view(mx.float16).reshape(out_dims, groups)
        d = d.astype(mx.float32)
        unsigned = blocks[..., 2:] ^ mx.array(0x80, dtype=mx.uint8)
        weights[f"{prefix}.weight"] = unsigned.reshape(out_dims, -1).view(mx.uint32)
        weights[f"{prefix}.scales"] = d
        weights[f"{prefix}.biases"] = -128 * d

    def iq2(weights, prefix, blocks):
        """Turn IQ2_XXS blocks into the weight and scales the imported layers take."""
        weights[f"{prefix}.weight"], weights[f"{prefix}.scales"] = (
            bolt.iq2xxs_planes(blocks)
        )

    def layout(model, weights):
        """Put Bolt's layers in the model and return the weights under their names."""
        # NVIDIA's checkpoint wraps the language model in a vision-language
        # model. The vision tensors stay on disk.
        weights = {
            key.removeprefix("language_model."): value
            for key, value in weights.items()
            if key.startswith("language_model.")
        }
        layers = model.backbone.layers
        for i, block in enumerate(layers):
            prefix = f"backbone.layers.{i}.mixer"
            if block.block_type == "*":
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    q8(weights, f"{prefix}.{name}", block.mixer, name)
            elif block.block_type == "M":
                for name in ("in_proj", "out_proj"):
                    key = f"{prefix}.{name}"
                    packed = weights.pop(f"{key}.weight")
                    setattr(
                        block.mixer,
                        name,
                        bolt.NVFP4Linear(packed.shape[1] * 2, packed.shape[0]),
                    )
                    weights[f"{key}.weight"] = packed.view(mx.uint32)
                    weights[f"{key}.scales"] = weights.pop(
                        f"{key}.weight_scale"
                    ).view(mx.uint8)
                    weights[f"{key}.global_scale"] = weights.pop(
                        f"{key}.weight_scale_2"
                    )
                layers[i] = _bolt_block(block, bolt)
            elif block.block_type == "E":
                # Each MoE layer has its own expert count and width.
                sizes = {
                    key: value
                    for key, value in index.block_configs[i].items()
                    if key != "block_type"
                }
                args = replace(model.args, **sizes)
                mixer = block.mixer = NemotronHMoE(args)
                for name in ("fc1_latent_proj", "fc2_latent_proj"):
                    q8(weights, f"{prefix}.{name}", mixer, name)
                experts = args.n_routed_experts
                mixer.switch_mlp = bolt.IQ2SwitchMLP(
                    args.moe_latent_size, args.moe_intermediate_size, experts
                )
                for source, target in (("up_proj", "fc1"), ("down_proj", "fc2")):
                    iq2(
                        weights,
                        f"{prefix}.switch_mlp.{target}",
                        mx.stack(
                            [
                                weights.pop(f"{prefix}.experts.{e}.{source}.weight")
                                for e in range(experts)
                            ]
                        ),
                    )
                shared = mixer.shared_experts
                width = args.moe_shared_expert_intermediate_size
                shared.up_proj = bolt.IQ2Linear(args.hidden_size, width)
                shared.down_proj = bolt.IQ2Linear(width, args.hidden_size)
                for name in ("up_proj", "down_proj"):
                    key = f"{prefix}.shared_experts.{name}"
                    iq2(weights, key, weights.pop(f"{key}.weight")[None])
                layers[i] = _bolt_block(block, bolt)
        q8(weights, "lm_head", model, "lm_head")
        return weights

    return layout


def load_streaming_model(
    index: ModelOptIndex,
    *,
    expert_budget_gib: float = 8.0,
    expert_mode: str = "auto",
    workers: int = 6,
    trust_remote_code: bool = False,
    expert_stats: bool = False,
    round_activations: bool = False,
    fp8_kernels: bool = True,
    model_file=None,
):
    """Load a checkpoint through MLX-LM with the adapter's quantized modules.

    Returns the model, the tokenizer, one expert pool per MoE layer and the
    expert reader. In resident mode every expert is loaded and the reader is
    closed. In stream mode the pools load experts as the router selects them,
    and the caller closes the reader. ``model_file`` is the model file
    Nemotron 3.5 Bolt is imported from; other checkpoints take none.
    """
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.utils import _get_classes

    model_dir = index.model_dir
    # MLX-LM resolves the model class itself, so its module layout can change.
    model_config = {
        "num_hidden_layers": index.num_layers,
        # This adapter builds every quantized module itself.
        # Without this, MLX-LM reads hf_quant_config.json and
        # fails on it (KeyError: 'quant_method').
        "quantization_config": None,
    }
    if index.language_config:
        # A vision-language checkpoint: MLX-LM builds its language model.
        model_config.update(index.language_config, model_file=None)
    model_class, _ = _get_classes({**index.config, **model_config})
    expert_mode, slots, _ = expert_plan(index, expert_mode, expert_budget_gib)

    reader = ExpertReader(index, workers=workers)
    try:
        pools = {
            layer: ExpertPool(index, reader, layer, slots, expert_stats=expert_stats)
            for layer in index.moe_layers
        }
        with _SANITIZER_LOCK:
            previous = model_class.sanitize
            sanitize = _resident_sanitizer(
                index, pools, previous, round_activations, fp8_kernels
            )
            if index.bolt:
                layout = _bolt_layout(index, import_model_file(model_file))
                model_class.sanitize = lambda model, weights: sanitize(
                    model, layout(model, weights)
                )
            else:
                model_class.sanitize = sanitize
            try:
                model, tokenizer = load(
                    str(model_dir),
                    lazy=True,
                    trust_remote_code=trust_remote_code,
                    model_config=model_config,
                )
            finally:
                model_class.sanitize = previous

        if index.bolt:
            # One layer at a time: a layer's stacked experts replace the
            # per-expert tensors before the next layer is read.
            for layer in model.layers:
                mx.eval(layer.parameters())
        mx.eval(model.parameters())
        if expert_mode == "resident":
            for pool in pools.values():
                pool.preload_all()
            reader.close()
        else:
            for pool in pools.values():
                pool.evaluate()
        return model, tokenizer, pools, reader
    except BaseException:
        reader.close()
        raise


@contextlib.contextmanager
def streaming_model(*args, **kwargs):
    """Yield what load_streaming_model returns and close the expert reader on exit."""
    model, tokenizer, pools, reader = load_streaming_model(*args, **kwargs)
    try:
        yield model, tokenizer, pools, reader
    finally:
        reader.close()


def aggregate_stats(
    pools: dict[int, ExpertPool], reader: ExpertReader, expert_stats: bool = False
) -> dict:
    """Aggregate cache and reader counters across every MoE layer pool."""
    expert_mode = (
        "resident" if all(pool.fully_resident for pool in pools.values()) else "stream"
    )
    stats = {
        "expert_mode": expert_mode,
        "hits": sum(pool.hits for pool in pools.values()),
        "misses": sum(pool.misses for pool in pools.values()),
        "evictions": sum(pool.evictions for pool in pools.values()),
        "bytes_read": reader.bytes_read,
        "useful_bytes": reader.useful_bytes,
        "reads": reader.reads,
    }
    if expert_stats:
        stats.update(
            experts_loaded=sum(len(pool.id_to_slot) for pool in pools.values()),
            cold_misses=sum(pool.cold_misses for pool in pools.values()),
            capacity_misses=sum(pool.capacity_misses for pool in pools.values()),
        )
        if expert_mode == "stream":
            stats["unique_experts_accessed"] = sum(
                len(pool._run_accessed_experts) for pool in pools.values()
            )
            generation = sum(pool.generation for pool in pools.values())
            for name, value in zip(
                ("hits", "misses", "evictions", "bytes_read"), generation
            ):
                stats[f"generation_{name}"] = int(value)
    return stats
