# Copyright (c) 2026 the nvfp4-stream authors
# SPDX-License-Identifier: Apache-2.0

"""Check the Nemotron 3.5 Bolt layout on a small generated checkpoint.

python3 tests/test_bolt.py <path to nemotron_bolt.py>

The checkpoint has NVIDIA's tensor names and formats (IQ2_XXS experts of two
sizes, Q8_0, NVFP4, vision tensors to leave out). The loaded model must
produce the logits of MLX-LM's Nemotron-H model holding the same weights as
dense matrices, for a whole prompt and for cached steps that end in single
tokens, which run on the imported one-token block kernels.
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models import nemotron_h
from mlx_lm.models.nemotron_h.layers import NemotronHMoE

from nvfp4_stream.cli import main
from nvfp4_stream.index import ModelOptIndex
from nvfp4_stream.runtime import import_model_file, streaming_model

H, VOCAB, LATENT, SHARED = 512, 256, 256, 512
HEADS, HEAD_DIM, GROUPS, STATE, KERNEL = 8, 64, 2, 32, 4
BLOCKS = [
    {"block_type": "mamba"},
    {
        "block_type": "moe",
        "n_routed_experts": 12,
        "moe_intermediate_size": 256,
        "num_experts_per_tok": 9,
    },
    {"block_type": "mamba"},
    {"block_type": "attention"},
    {
        "block_type": "moe",
        "n_routed_experts": 16,
        "moe_intermediate_size": 512,
        "num_experts_per_tok": 9,
    },
]
LANGUAGE = {
    "model_type": "nemotron_h_puzzle",
    "vocab_size": VOCAB,
    "hidden_size": H,
    "intermediate_size": 512,
    "max_position_embeddings": 1024,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "attention_bias": False,
    "mamba_num_heads": HEADS,
    "mamba_head_dim": HEAD_DIM,
    "mamba_proj_bias": False,
    "ssm_state_size": STATE,
    "conv_kernel": KERNEL,
    "n_groups": GROUPS,
    "mlp_bias": False,
    "layer_norm_epsilon": 1e-5,
    "use_bias": False,
    "use_conv_bias": True,
    "moe_latent_size": LATENT,
    "moe_shared_expert_intermediate_size": SHARED,
    "n_group": 1,
    "topk_group": 1,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 5.0,
    "time_step_limit": [0.0, {"__float__": "Infinity"}],
    "layers_block_type": [block["block_type"] for block in BLOCKS],
    "block_configs": BLOCKS,
}
LIMITS = ((mx.float32, 1e-4, 3e-2), (mx.bfloat16, 6e-2, 6e-2))
FP4 = np.array(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32
)


def bf16(values):
    """Round float32 values to the nearest BF16 value (ties to even)."""
    bits = np.asarray(values, np.float32).view(np.uint32)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.view(np.float32)


def e4m3(code):
    """Decode E4M3 bytes to float32."""
    exponent, mantissa = (code >> 3) & 15, (code & 7).astype(np.float32)
    value = np.where(
        exponent == 0,
        mantissa / 8 * 2.0**-6,
        (1 + mantissa / 8) * 2.0 ** (exponent - 7.0),
    )
    return np.where(code >> 7, -value, value).astype(np.float32)


class Checkpoint:
    """Generate tensors in NVIDIA's layout and the dense matrices they encode."""

    def __init__(self, dtype, bolt):
        self.rng = np.random.default_rng(0)
        self.dtype = dtype
        self.bolt = bolt
        self.source = {}
        self.dense = {}

    def floats(self, name, values, dtype=None):
        """Add a float tensor, rounded to BF16, to the checkpoint and the reference."""
        values = bf16(values)
        self.source[f"language_model.{name}"] = mx.array(values).astype(
            dtype or self.dtype
        )
        self.dense[name] = mx.array(values)

    def normal(self, name, shape, scale=1.0):
        """Add a float tensor of normal values."""
        self.floats(name, self.rng.normal(size=shape) * scale)

    def iq2(self, out_dims, in_dims):
        """IQ2_XXS: per 256 weights an fp16 scale, then eight 8-byte sub-blocks.

        The dense matrix is what the IQ2_XXS layer returns for unit vectors,
        64 at a time: the layer's kernel for that many rows adds in float32.
        """
        blocks = self.rng.integers(
            0, 256, (out_dims, in_dims // 256, 66), dtype=np.uint8
        )
        scale = self.rng.uniform(0.5, 1.5, blocks.shape[:2]) / (50 * in_dims**0.5)
        blocks[..., :2] = scale.astype(np.float16)[..., None].view(np.uint8)
        blocks = mx.array(blocks)
        layer = self.bolt.IQ2Linear(in_dims, out_dims)
        layer.weight, layer.scales = self.bolt.iq2xxs_planes(blocks[None])
        eye = mx.eye(in_dims)
        rows = [layer(eye[i : i + 64]) for i in range(0, in_dims, 64)]
        return blocks, mx.concatenate(rows).T

    def q8(self, name, out_dims, in_dims):
        """Q8_0: per 32 weights an fp16 scale, then 32 int8 values."""
        blocks = self.rng.integers(
            0, 256, (out_dims, in_dims // 32, 34), dtype=np.uint8
        )
        scale = self.rng.uniform(0.5, 1.5, blocks.shape[:2]) / (74 * in_dims**0.5)
        blocks[..., :2] = scale.astype(np.float16)[..., None].view(np.uint8)
        d = blocks[..., :2].copy().view(np.float16).astype(np.float32)
        dense = d * blocks[..., 2:].view(np.int8)
        self.source[f"language_model.{name}.weight"] = mx.array(blocks)
        self.dense[f"{name}.weight"] = mx.array(dense.reshape(out_dims, in_dims))

    def nvfp4(self, name, out_dims, in_dims):
        """ModelOpt NVFP4: 4-bit values, an E4M3 scale per 16, one F32 scale."""
        packed = self.rng.integers(0, 256, (out_dims, in_dims // 2), dtype=np.uint8)
        scales = self.rng.integers(
            0x30, 0x48, (out_dims, in_dims // 16), dtype=np.uint8
        )
        scale_2 = np.float32(1 / (4.4 * in_dims**0.5))
        values = np.stack([FP4[packed & 15], FP4[packed >> 4]], axis=-1)
        dense = values.reshape(out_dims, in_dims) * np.repeat(e4m3(scales), 16, axis=1)
        prefix = f"language_model.{name}"
        self.source[f"{prefix}.weight"] = mx.array(packed)
        self.source[f"{prefix}.weight_scale"] = mx.array(scales)
        self.source[f"{prefix}.weight_scale_2"] = mx.array(scale_2)
        self.dense[f"{name}.weight"] = mx.array(dense * scale_2)

    def build(self):
        """Generate every tensor of the small model."""
        inner = HEADS * HEAD_DIM
        conv = inner + 2 * GROUPS * STATE
        self.normal("backbone.embeddings.weight", (VOCAB, H))
        self.normal("backbone.norm_f.weight", (H,), 0.1)
        self.dense["backbone.norm_f.weight"] += 1
        self.source["language_model.backbone.norm_f.weight"] += 1
        self.q8("lm_head", VOCAB, H)
        for i, block in enumerate(BLOCKS):
            layer = f"backbone.layers.{i}"
            mixer = f"{layer}.mixer"
            self.floats(f"{layer}.norm.weight", np.ones(H))
            if block["block_type"] == "mamba":
                self.floats(f"{mixer}.A_log", np.log(np.arange(1, HEADS + 1)))
                self.floats(f"{mixer}.D", np.ones(HEADS))
                self.normal(f"{mixer}.dt_bias", (HEADS,), 0.5)
                self.normal(f"{mixer}.conv1d.bias", (conv,), 0.1)
                # Stored as (channels, 1, kernel); MLX wants (channels, kernel, 1).
                self.normal(f"{mixer}.conv1d.weight", (conv, 1, KERNEL), 0.5)
                self.dense[f"{mixer}.conv1d.weight"] = self.dense[
                    f"{mixer}.conv1d.weight"
                ].moveaxis(2, 1)
                self.floats(f"{mixer}.norm.weight", np.ones(inner))
                self.nvfp4(f"{mixer}.in_proj", inner + conv + HEADS, H)
                self.nvfp4(f"{mixer}.out_proj", H, inner)
            elif block["block_type"] == "attention":
                heads, kv, dim = 4, 2, 32
                self.q8(f"{mixer}.q_proj", heads * dim, H)
                self.q8(f"{mixer}.k_proj", kv * dim, H)
                self.q8(f"{mixer}.v_proj", kv * dim, H)
                self.q8(f"{mixer}.o_proj", H, heads * dim)
            else:
                experts, width = (
                    block["n_routed_experts"],
                    block["moe_intermediate_size"],
                )
                # The router is BF16 in the checkpoint; the fused MoE kernel reads BF16.
                self.floats(
                    f"{mixer}.gate.weight",
                    self.rng.normal(size=(experts, H)) * H**-0.5,
                    mx.bfloat16,
                )
                bias = self.rng.normal(size=experts).astype(np.float32) * 0.1
                if self.dtype == mx.bfloat16:
                    # BF16 router sums flip near-ties between this few experts, and a
                    # flip is not a rounding error. Here the bias decides the selection;
                    # the float32 checkpoint routes on the input.
                    bias += 2 * self.rng.permutation(experts).astype(np.float32)
                self.source[f"language_model.{mixer}.gate.e_score_correction_bias"] = (
                    mx.array(bias)
                )
                self.dense[f"{mixer}.gate.e_score_correction_bias"] = mx.array(bias)
                self.q8(f"{mixer}.fc1_latent_proj", LATENT, H)
                self.q8(f"{mixer}.fc2_latent_proj", H, LATENT)
                for source, target, shape in (
                    ("up_proj", "fc1", (width, LATENT)),
                    ("down_proj", "fc2", (LATENT, width)),
                ):
                    stacked = []
                    for expert in range(experts):
                        blocks, dense = self.iq2(*shape)
                        self.source[
                            f"language_model.{mixer}.experts.{expert}.{source}.weight"
                        ] = blocks
                        stacked.append(dense)
                    self.dense[f"{mixer}.switch_mlp.{target}.weight"] = mx.stack(
                        stacked
                    )
                for name, shape in (
                    ("up_proj", (SHARED, H)),
                    ("down_proj", (H, SHARED)),
                ):
                    key = f"{mixer}.shared_experts.{name}.weight"
                    self.source[f"language_model.{key}"], self.dense[key] = self.iq2(
                        *shape
                    )
        # Tensors of the vision-language wrapper, which the loader leaves out.
        self.source["mlp1.0.weight"] = mx.zeros((8,))
        self.source["vision_model.cls_token"] = mx.zeros((8,))

    def write(self, path):
        """Write the checkpoint directory: configs, one shard and a tokenizer."""
        (path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "nemotron_h_omni",
                    "llm_config": LANGUAGE,
                    "eos_token_id": 2,
                    "quantization_config": {"quant_algo": "Q8_0"},
                }
            )
        )
        (path / "hf_quant_config.json").write_text(
            json.dumps({"quantization": {"quant_algo": "MIXED_PRECISION"}})
        )
        mx.save_safetensors(str(path / "model-00001-of-00001.safetensors"), self.source)
        from tokenizers import Tokenizer, models, pre_tokenizers

        tokenizer = Tokenizer(
            models.WordLevel({f"t{i}": i for i in range(VOCAB)}, unk_token="t0")
        )
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.save(str(path / "tokenizer.json"))
        (path / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "PreTrainedTokenizerFast",
                    "bos_token": "t1",
                    "eos_token": "t2",
                    "unk_token": "t0",
                }
            )
        )


def reference(index, dense):
    """MLX-LM's Nemotron-H model with every weight as a dense matrix."""
    args = nemotron_h.ModelArgs.from_dict(index.language_config)
    model = nemotron_h.Model(args)
    for block, sizes in zip(model.layers, BLOCKS):
        if block.block_type == "E":
            sizes = {key: value for key, value in sizes.items() if key != "block_type"}
            block.mixer = NemotronHMoE(replace(args, **sizes))
    model.load_weights(list(dense.items()), strict=True)
    mx.eval(model.parameters())
    return model


def error(got, want):
    """Return the largest absolute difference over the largest reference value."""
    got, want = got.astype(mx.float32), want.astype(mx.float32)
    return (mx.abs(got - want).max() / mx.abs(want).max()).item()


def run(model_file):
    """Compare the loaded model with the dense reference in float32 and BF16."""
    bolt = import_model_file(model_file)
    tokens = mx.array([[(7 * i + 3) % VOCAB for i in range(44)]])
    # Float32 separates a layout error from rounding; BF16 is the checkpoint's type.
    # Single tokens run on kernels that add in float32. A prompt runs the routed
    # experts on a kernel that multiplies BF16 tiles, in either type.
    for dtype, single_limit, prompt_limit in LIMITS:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "NVIDIA-Nemotron-3.5-Bolt-test"
            path.mkdir()
            checkpoint = Checkpoint(dtype, bolt)
            checkpoint.build()
            checkpoint.write(path)
            index = ModelOptIndex(path)
            assert (
                index.bolt
                and index.moe_layers == ()
                and index.num_layers == len(BLOCKS)
            )
            want = reference(index, checkpoint.dense)(tokens)
            with streaming_model(index, model_file=model_file) as (model, _, pools, _):
                assert pools == {}
                assert model.layers[1].mixer.gate.weight.shape == (12, H)
                assert model.layers[4].mixer.gate.weight.shape == (16, H)
                whole = error(model(tokens), want)
                # The same tokens through a cache: long chunk, short chunk, single tokens.
                cache = model.make_cache()
                pieces = [
                    model(tokens[:, :37], cache=cache),
                    model(tokens[:, 37:41], cache=cache),
                ]
                pieces += [
                    model(tokens[:, i : i + 1], cache=cache) for i in range(41, 44)
                ]
                chunked = error(mx.concatenate(pieces, axis=1), want)
                # Single tokens from an empty cache: the fused one-token blocks.
                cache = model.make_cache()
                pieces = [model(tokens[:, i : i + 1], cache=cache) for i in range(12)]
                single = error(mx.concatenate(pieces, axis=1), want[:, :12])
            print(
                f"{dtype}: single tokens {single:.2e} (limit {single_limit:.0e}), "
                f"whole prompt {whole:.2e}, cached chunks {chunked:.2e} "
                f"(limit {prompt_limit:.0e})"
            )
            assert single < single_limit, single
            assert whole < prompt_limit and chunked < prompt_limit, (whole, chunked)
            if dtype == mx.bfloat16:
                main(
                    [
                        "--model",
                        str(path),
                        "--model-file",
                        str(model_file),
                        "--raw-prompt",
                        "--prompt",
                        "t5 t9 t11 t40",
                        "--max-tokens",
                        "6",
                        "--quiet-inference",
                    ]
                )
    print("Nemotron 3.5 Bolt layout: PASS")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
