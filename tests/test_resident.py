# Copyright (c) 2026 the nvfp4-stream authors
# SPDX-License-Identifier: Apache-2.0

"""Check expert arithmetic, disk loading, eviction, and resident reuse."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nvfp4_stream.index import NVFP4_SCALE_DENOM, ModelOptIndex
from nvfp4_stream.reader import ExpertReader
from nvfp4_stream.runtime import (
    ExpertPool,
    _expert_module,
    _static_fp8_module,
    _static_nvfp4_module,
    aggregate_stats,
    expert_plan,
)


def run(device) -> None:
    """Run numerical and cache-lifecycle smoke checks on one MLX device."""
    mx.set_default_device(device)
    mx.random.seed(0)
    experts, top_k, dims = 4, 2, 32
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model"
        path.mkdir()
        (path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "nemotron_h",
                    "layers_block_type": ["moe"],
                    "n_routed_experts": experts,
                    "num_experts_per_tok": top_k,
                }
            )
        )
        (path / "hf_quant_config.json").write_text(
            json.dumps({"quantization": {"quant_algo": "MIXED_PRECISION"}})
        )
        source = {}
        dense = {}
        quantized = {}
        input_global_scales = {
            "up_proj": mx.array(4.0, dtype=mx.float32),
            "down_proj": mx.array(64.0, dtype=mx.float32),
        }
        for expert in range(experts):
            dense[expert] = {}
            for projection in ("up_proj", "down_proj"):
                weight = mx.random.normal((dims, dims), dtype=mx.float32)
                global_scale = mx.max(mx.abs(weight)).astype(mx.float32)
                qweight, scales = mx.quantize(
                    weight,
                    group_size=16,
                    bits=4,
                    mode="nvfp4",
                    global_scale=global_scale,
                )
                dequant = mx.dequantize(
                    qweight,
                    scales,
                    group_size=16,
                    bits=4,
                    mode="nvfp4",
                    global_scale=global_scale,
                    dtype=mx.bfloat16,
                )
                mx.eval(qweight, scales, global_scale, dequant)
                quantized[(expert, projection)] = (qweight, scales, global_scale)
                prefix = f"backbone.layers.0.mixer.experts.{expert}.{projection}"
                q_u8 = np.asarray(qweight).view(np.uint8).reshape(dims, dims // 2)
                source[f"{prefix}.weight"] = mx.array(q_u8)
                source[f"{prefix}.weight_scale"] = scales
                source[f"{prefix}.weight_scale_2"] = (
                    global_scale / NVFP4_SCALE_DENOM
                ).reshape(1)
                source[f"{prefix}.input_scale"] = (
                    input_global_scales[projection] / NVFP4_SCALE_DENOM
                ).reshape(1)
                dense[expert][projection] = dequant
        mx.save_safetensors(str(path / "model-00001-of-00001.safetensors"), source)

        index = ModelOptIndex(path)
        assert index.expert_formats == {0: {"up_proj": "nvfp4", "down_proj": "nvfp4"}}

        # One plan gives the mode, the cache slots and the default prompt chunk.
        assert expert_plan(index, "resident") == ("resident", experts, 2048)
        assert expert_plan(index, "resident", resident_chunk=512).prefill_chunk == 512
        slot_gib = index.expert_summary["bytes_per_slot_set"] / (1 << 30)
        assert expert_plan(index, "stream", 3.5 * slot_gib) == ("stream", 3, 1)
        assert expert_plan(index, "stream", 99.0) == (
            "stream",
            experts,
            experts // top_k,
        )
        try:
            expert_plan(index, "stream", 1.5 * slot_gib)
            raise AssertionError("a budget under top-k slots must be refused")
        except ValueError as error:
            assert "top-k needs 2" in str(error)

        # The same language model inside a vision-language checkpoint
        # (Nemotron 3.5 Super VL): the index drops the prefix and the vision
        # tensors.
        omni_path = Path(tmp) / "omni"
        omni_path.mkdir()
        (omni_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "nemotron_h_omni",
                    "llm_config": {
                        **json.loads((path / "config.json").read_text()),
                        "time_step_limit": [0.0, {"__float__": "Infinity"}],
                    },
                }
            )
        )
        (omni_path / "hf_quant_config.json").write_text(
            json.dumps(
                {
                    "quantization": {
                        "quant_algo": "MIXED_PRECISION",
                        "quantized_layers": {
                            "language_model.backbone.layers.0.mixer.experts": {
                                "quant_algo": "W4A16_NVFP4"
                            }
                        },
                    }
                }
            )
        )
        mx.save_safetensors(
            str(omni_path / "model-00001-of-00001.safetensors"),
            {
                **{f"language_model.{key}": value for key, value in source.items()},
                "vision_model.weight": mx.zeros((2, 2)),
            },
        )
        omni_index = ModelOptIndex(omni_path)
        assert omni_index.tensors.keys() == index.tensors.keys()
        assert (omni_index.moe_layers, omni_index.num_experts, omni_index.top_k) == (
            index.moe_layers,
            index.num_experts,
            index.top_k,
        )
        assert omni_index.expert_formats == {
            0: {"up_proj": "nvfp4_w4a16", "down_proj": "nvfp4_w4a16"}
        }
        assert omni_index.language_config["model_type"] == "nemotron_h"
        assert omni_index.language_config["time_step_limit"] == [0.0, float("inf")]
        # A W4A16 export without activation scales, its metadata naming each
        # expert projection (Nemotron 3.5 Lightning).
        w4a16_path = Path(tmp) / "w4a16"
        w4a16_path.mkdir()
        (w4a16_path / "config.json").write_text((path / "config.json").read_text())
        weights_only = {
            key: value
            for key, value in source.items()
            if not key.endswith(".input_scale")
        }
        mx.save_safetensors(
            str(w4a16_path / "model-00001-of-00001.safetensors"), weights_only
        )
        quant_path = w4a16_path / "hf_quant_config.json"
        for layers, formats in (
            (
                {
                    key.removesuffix(".weight"): {"quant_algo": "W4A16_NVFP4"}
                    for key in weights_only
                    if key.endswith(".weight")
                },
                {0: {"up_proj": "nvfp4_w4a16", "down_proj": "nvfp4_w4a16"}},
            ),
            ({}, None),
        ):
            quant_path.write_text(
                json.dumps(
                    {
                        "quantization": {
                            "quant_algo": "MIXED_PRECISION",
                            "quantized_layers": layers,
                        }
                    }
                )
            )
            try:
                w4a16_index = ModelOptIndex(w4a16_path)
            except ValueError as error:
                assert formats is None and "need input_scale" in str(error)
                continue
            assert w4a16_index.expert_formats == formats
            w4a16_reader = ExpertReader(w4a16_index)
            try:
                row = w4a16_reader.read_experts(0, [1])[1]["up_proj"]
                full = ExpertReader(index)
                try:
                    wanted = full.read_experts(0, [1])[1]["up_proj"]
                finally:
                    full.close()
                assert row["input_global_scale"] is None
                assert mx.array_equal(row["weight"], wanted["weight"])
                pool = ExpertPool(w4a16_index, w4a16_reader, layer=0, slots=experts)
                pool.preload_all()
                assert not pool.input_global_scale_arrays
            finally:
                w4a16_reader.close()

        reader = ExpertReader(index)
        try:
            stats_pool = ExpertPool(index, reader, layer=0, slots=2, expert_stats=True)
            stats_pool.ensure([0, 1])
            stats_pool.ensure([2], generation=True)
            stats_pool.ensure([0, 2], generation=True)
            stats = aggregate_stats({0: stats_pool}, reader, expert_stats=True)
            assert stats["misses"] == 4
            assert stats["generation_hits"] == 1
            assert stats["generation_misses"] == stats["generation_evictions"] == 2
            assert 0 < stats["generation_bytes_read"] < stats["bytes_read"]
            assert stats["cold_misses"] == 3
            assert stats["capacity_misses"] == 1
            assert stats["misses"] == (stats["cold_misses"] + stats["capacity_misses"])
            assert stats["unique_experts_accessed"] == 3
            assert stats["experts_loaded"] == 2

            stats_pool.reset_stats()
            reader.reset_stats()
            stats_pool.ensure([1])
            stats = aggregate_stats({0: stats_pool}, reader, expert_stats=True)
            assert stats["misses"] == stats["capacity_misses"] == 1
            assert stats["cold_misses"] == 0
            assert stats["unique_experts_accessed"] == 1

            pool = ExpertPool(index, reader, layer=0, slots=experts, expert_stats=True)
            module = _expert_module(pool, round_activations=True)
            module._forward = mx.compile(module._forward, inputs=pool.tensors)
            x = mx.random.normal((1, 1, dims), dtype=mx.bfloat16)
            indices = mx.array([[[0, 2]]], dtype=mx.uint32)
            streamed = module(x, indices)

            def nvfp4_roundtrip(value, projection):
                global_scale = input_global_scales[projection]
                qvalue, scales = mx.quantize(
                    value,
                    group_size=16,
                    bits=4,
                    mode="nvfp4",
                    global_scale=global_scale,
                )
                return mx.dequantize(
                    qvalue,
                    scales,
                    group_size=16,
                    bits=4,
                    mode="nvfp4",
                    global_scale=global_scale,
                    dtype=value.dtype,
                )

            x_quantized = nvfp4_roundtrip(x, "up_proj")
            reference = []
            for expert in (0, 2):
                up = x_quantized @ dense[expert]["up_proj"].T
                activated = nvfp4_roundtrip(nn.relu2(up), "down_proj")
                reference.append(activated @ dense[expert]["down_proj"].T)
            expected = mx.stack(reference, axis=2)
            mx.eval(streamed, expected)
            if not mx.allclose(streamed, expected, rtol=3e-2, atol=1).item():
                raise AssertionError(
                    f"streamed result mismatch: {streamed} != {expected}"
                )

            pool.preload_all()
            pool.reset_stats()
            reader.reset_stats()
            reads = reader.reads
            hits = pool.hits
            resident = module(x, indices)
            mx.eval(resident)
            if reader.reads != reads:
                raise AssertionError("resident forward read checkpoint payload")
            if pool.hits != hits:
                raise AssertionError("resident forward consulted the streamed cache")
            if not mx.allclose(resident, streamed, rtol=0, atol=0).item():
                raise AssertionError(
                    f"resident result differs from streamed: {resident} != {streamed}"
                )
            stats = aggregate_stats({0: pool}, reader, expert_stats=True)
            assert stats["experts_loaded"] == experts
            assert "unique_experts_accessed" not in stats
            assert stats["misses"] == stats["cold_misses"] == 0
            assert stats["capacity_misses"] == 0

            qweight, scales, global_scale = quantized[(0, "up_proj")]
            static = _static_nvfp4_module(
                qweight.shape, scales.shape, bias=False, round_activations=True
            )
            static.weight = mx.expand_dims(qweight, 0)
            static.scales = mx.expand_dims(scales, 0)
            static.global_scale = global_scale.reshape((1,))
            static.input_global_scale = input_global_scales["up_proj"]
            static_result = static(x)
            static_expected = x_quantized @ dense[0]["up_proj"].T
            mx.eval(static_result, static_expected)
            if not mx.allclose(
                static_result, static_expected, rtol=3e-2, atol=1
            ).item():
                raise AssertionError(
                    "static NVFP4 result mismatch: "
                    f"{static_result} != {static_expected}"
                )
            static._round_activations = False
            static_result = static(x)
            static_expected = x @ dense[0]["up_proj"].T
            mx.eval(static_result, static_expected)
            assert mx.allclose(static_result, static_expected, rtol=3e-2, atol=1).item()

            # FP8 as stored by ModelOpt: E4M3 bytes and one float scale.
            fp8_scale = mx.array(0.0173, mx.float32)
            # Own keys: the checks below depend on the global random stream.
            fp8_keys = mx.random.split(mx.random.key(1))
            fp8_bytes = mx.to_fp8(
                mx.random.normal((dims, 2 * dims), key=fp8_keys[0]) / fp8_scale
            )
            fp8 = _static_fp8_module(fp8_bytes.shape, bias=False)
            fp8.weight = fp8_bytes.view(mx.uint32)
            fp8.scales = mx.full((dims, 2 * dims // 32), 127, dtype=mx.uint8)
            fp8.output_scale = fp8_scale
            fp8_x = mx.random.normal((1, 3, 2 * dims), key=fp8_keys[1])
            fp8_expected = (
                fp8_x @ (mx.from_fp8(fp8_bytes, dtype=mx.float32) * fp8_scale).T
            )
            assert mx.allclose(fp8(fp8_x), fp8_expected, rtol=1e-4, atol=1e-4).item()
        finally:
            reader.close()

        qwen_path = Path(tmp) / "qwen-moe"
        qwen_path.mkdir()
        (qwen_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3_5_moe",
                    "text_config": {
                        "num_hidden_layers": 1,
                        "num_experts": experts,
                        "num_experts_per_tok": 1,
                    },
                }
            )
        )
        (qwen_path / "hf_quant_config.json").write_text(
            json.dumps(
                {
                    "quantization": {
                        "quant_algo": "MIXED_PRECISION",
                        "quantized_layers": {
                            "model.language_model.layers.0.mlp.experts": {
                                "quant_algo": "W4A16_NVFP4",
                            },
                        },
                    },
                }
            )
        )
        qwen_source = {
            key.replace(
                "backbone.layers.0.mixer", "model.language_model.layers.0.mlp"
            ): value
            for key, value in source.items()
        }
        for expert in range(experts):
            for part in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                shifted = (expert + 1) % experts
                qwen_source[
                    f"model.language_model.layers.0.mlp.experts.{expert}.gate_proj.{part}"
                ] = source[f"backbone.layers.0.mixer.experts.{shifted}.up_proj.{part}"]
            # W4A16 must ignore differing activation scales across experts.
            for projection in ("gate_proj", "up_proj", "down_proj"):
                qwen_source[
                    f"model.language_model.layers.0.mlp.experts.{expert}.{projection}.input_scale"
                ] = mx.array([expert + 1.0])
        mx.save_safetensors(str(qwen_path / "model.safetensors"), qwen_source)
        qwen_index = ModelOptIndex(qwen_path)
        assert set(qwen_index.expert_formats[0].values()) == {"nvfp4_w4a16"}
        qwen_reader = ExpertReader(qwen_index)
        try:
            x = mx.random.normal((1, 2, dims), dtype=mx.bfloat16)
            indices = mx.array([[[0], [1]]], dtype=mx.uint32)
            expected = []
            for token, expert in enumerate((0, 1)):
                value = x[:, token : token + 1]
                gate = value @ dense[(expert + 1) % experts]["up_proj"].T
                up = value @ dense[expert]["up_proj"].T
                expected.append((nn.silu(gate) * up) @ dense[expert]["down_proj"].T)
            expected = mx.expand_dims(mx.concatenate(expected, axis=1), 2)
            pool = ExpertPool(qwen_index, qwen_reader, layer=0, slots=1)
            module = _expert_module(pool)
            module._forward = mx.compile(module._forward, inputs=pool.tensors)
            streamed = module(x, indices)
            mx.eval(streamed, expected)
            assert mx.allclose(streamed, expected, rtol=3e-2, atol=1).item()
            assert pool.evictions == 1 and not pool.input_global_scale_arrays
            resident_pool = ExpertPool(qwen_index, qwen_reader, layer=0, slots=experts)
            resident_pool.preload_all()
            reads = qwen_reader.reads
            resident = _expert_module(resident_pool)(x, indices)
            mx.eval(resident)
            assert qwen_reader.reads == reads
            assert mx.allclose(resident, streamed, rtol=0, atol=0).item()
        finally:
            qwen_reader.close()

        quant_path = qwen_path / "hf_quant_config.json"
        quant_config = json.loads(quant_path.read_text())
        for layers, message in (
            ({}, "missing NVFP4 quantization metadata"),
            (
                {"model.language_model.layers.0.mlp.experts": {"quant_algo": "FP8"}},
                "unsupported NVFP4 algorithm",
            ),
        ):
            quant_config["quantization"]["quantized_layers"] = layers
            quant_path.write_text(json.dumps(quant_config))
            try:
                ModelOptIndex(qwen_path)
            except ValueError as error:
                assert message in str(error)
            else:
                raise AssertionError("invalid Qwen quantization metadata was accepted")

        prefix = "backbone.layers.0.mixer.experts.1.up_proj"
        for key, replacement in (
            (f"{prefix}.weight", source[f"{prefix}.weight"].reshape(dims // 2, dims)),
            (f"{prefix}.weight_scale", None),
        ):
            invalid = dict(source)
            if replacement is None:
                invalid.pop(key)
            else:
                invalid[key] = replacement
            mx.save_safetensors(str(path / "model-00001-of-00001.safetensors"), invalid)
            try:
                ModelOptIndex(path)
            except ValueError as error:
                assert "expert tensor layouts differ" in str(error)
            else:
                raise AssertionError("invalid expert layout was accepted")

        dense_path = Path(tmp) / "dense"
        dense_path.mkdir()
        (dense_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "nemotron_h",
                    "hybrid_override_pattern": "M",
                }
            )
        )
        (dense_path / "hf_quant_config.json").write_text(
            json.dumps({"quantization": {"quant_algo": "NVFP4"}})
        )
        mx.save_safetensors(
            str(dense_path / "model-00001-of-00001.safetensors"),
            {"backbone.layers.0.norm.weight": mx.ones((1,))},
        )
        dense_index = ModelOptIndex(dense_path)
        assert dense_index.num_layers == 1 and dense_index.moe_layers == ()
        assert dense_index.num_experts == dense_index.top_k == 0
        assert dense_index.expert_summary["bytes_per_slot_set"] == 0

        (dense_path / "hf_quant_config.json").write_text(
            json.dumps({"quantization": {"quant_algo": "FP8"}})
        )
        assert ModelOptIndex(dense_path).moe_layers == ()

        llama_path = Path(tmp) / "llama"
        llama_path.mkdir()
        (llama_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "num_hidden_layers": 32,
                    "quantization_config": {"quant_algo": "NVFP4"},
                }
            )
        )
        mx.save_safetensors(
            str(llama_path / "model-00001-of-00001.safetensors"),
            {"model.embed_tokens.weight": mx.ones((1,))},
        )
        llama_index = ModelOptIndex(llama_path)
        assert llama_index.num_layers == 32 and llama_index.moe_layers == ()

        (llama_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "num_hidden_layers": 32,
                    "torch_dtype": "bfloat16",
                }
            )
        )
        assert ModelOptIndex(llama_path).quant_algo == ""

        (llama_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen2",
                    "num_hidden_layers": 36,
                    "torch_dtype": "bfloat16",
                }
            )
        )
        qwen_index = ModelOptIndex(llama_path)
        assert qwen_index.num_layers == 36 and qwen_index.moe_layers == ()
        assert qwen_index.quant_algo == ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("metal", "cpu"), default="metal")
    args = parser.parse_args()
    run(mx.gpu if args.device == "metal" else mx.cpu)
    print(f"{args.device} streamed/resident NVFP4 smoke: PASS")
