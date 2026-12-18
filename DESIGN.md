# System design

## Why expert streaming works

Nemotron-H checkpoints combine Mamba and attention sequence-mixing layers with
dense or mixture-of-experts (MoE) feed-forward layers. In an MoE model, most
of the weight bytes are in expert feed-forward networks. Each MoE layer has
many experts, but a router selects only the top-k experts needed for each
token.

This divides the model into two kinds of data:

- Common weights are needed continuously: embeddings, attention, routers,
  normalization, and output layers. They remain in unified memory.
- Routed expert weights are needed only when selected. They can be kept in a
  bounded memory cache and reloaded from the checkpoint on demand.

The KV cache, current activations, and MLX working memory also remain in
unified memory.

## Streaming inference flow

Before inference, `ModelOptIndex` reads the checkpoint configuration and
safetensors headers. It records the file and byte range of every expert tensor
without loading the tensor data. MLX-LM then loads the common model weights.
The index validates each layer's expert layout and records its projection
formats.

Each MoE layer receives an `ExpertPool`: a fixed number of memory slots used as
that layer's expert cache. One slot holds one expert's NVFP4 projection
weights and scales: `up_proj` and `down_proj`, and `gate_proj` for Qwen. Pools
are independent because expert 10 in one layer has different weights from
expert 10 in another layer.

Inference then follows this path:

1. Prefill begins by processing a chunk of prompt tokens.
2. At each MoE layer, the router selects top-k expert IDs for those tokens.
3. The layer's pool checks which selected experts are already cached.
4. Missing experts are read from their safetensors byte ranges and copied
   into cache slots in unified memory.
5. Router expert IDs are remapped to their current slot IDs.
6. The NVFP4 expert computation runs from the cached slots.
7. Decode generates one token at a time and repeats the same lookup at every
   MoE layer.

The cache remains populated across prefill, decode, and repeated `--runs` in
the same process. Later tokens therefore reuse experts selected earlier.

## Cache replacement and reloads

Each pool is a least-recently-used (LRU) cache. A hit marks an expert as most
recently used. A miss takes an unused slot; once the pool is full, it evicts
the least-recently-used expert that is not also required by the current
forward pass. Protecting the current expert set prevents one load from
evicting another expert before the computation uses it.

A load is classified as:

- A cold miss when that layer/expert pair has never been loaded in this model
  process.
- A capacity miss when it was loaded before, evicted for space, and must now
  be reloaded.

Every miss loads an expert, so `misses = cold_misses + capacity_misses`.

`ExpertReader` reads experts from the checkpoint. It groups nearby tensor
ranges into larger reads and uses `--workers` reader threads for independent
ranges. The fill is synchronous: expert computation
waits until the selected experts are in their slots.

`--expert-budget-gib` is the total expert-cache budget across all MoE layers.
It determines one common slot count per layer, and must provide at least top-k
slots in every layer.

## Resident mode

Resident mode has enough memory for every expert. At startup, it loads every
expert's weights and scales into a complete bank of arrays for each MoE layer
and calls `mx.eval` so those arrays are materialized before inference. The
checkpoint files are then closed.

The arrays are indexed by expert ID: expert 347 is stored at index 347. When
the router selects experts 17 and 347, the NVFP4 computation reads indices 17
and 347 directly.

`auto` selects resident mode when the checkpoint source bytes fit within 75%
of physical memory minus 4 GiB; otherwise it selects streaming. For
checkpoints with routed experts, `--expert-mode resident` and
`--expert-mode stream` override that choice.

## Dense-only checkpoints

A checkpoint with no routed experts is loaded whole into unified memory and
runs in resident mode. `--compile-model` applies to dense Nemotron-H
checkpoints.

## FP8 weights

A ModelOpt FP8 tensor is E4M3 bytes and one float scale for the whole tensor.
MLX's `mxfp8` matmul kernel takes the same E4M3 bytes with a power-of-two
scale for every 32 values. The loader keeps the bytes as they are, sets every
group scale to 2^0, and replaces the linear layer with one that calls
`mx.quantized_matmul` in `mxfp8` mode and multiplies the result by the tensor
scale. The weight costs one byte per value in memory, plus one scale byte per
32 values.

A tensor is expanded to BF16 instead when it does not belong to a plain linear
layer, when its input width is not a multiple of 32, or when its scale is not a
single value. `--no-fp8-kernels` expands every FP8 tensor.

## Prefill and compilation

Resident prefill defaults to 2048 tokens. Streaming prefill defaults to
`floor(slots_per_layer / top_k)`, limiting the worst-case selected expert set
to the cache capacity. `--prefill-chunk` overrides either default.

`--compile` compiles the numerical NVFP4 expert computation. Cache slots are
fixed MLX tensors, so their contents change without recompilation.

`--compile-model` compiles the complete one-token decode step of a Nemotron-H
model in resident expert mode. MLX-LM's caches determine what the compiled
step carries:

- Mamba state compiles as it is. MLX-LM keeps the convolution history and SSM
  state as arrays in a list, and a compiled step that registers those lists as
  `mx.compile` inputs and outputs carries the state from token to token.
- MLX-LM's attention `KVCache` does not. It tracks its write position in a
  Python integer, which a compiled function advances only while it is traced,
  so every later token would be written to the same position.

`enable_model_compile` therefore gives the model a `StaticKVCache` for each
attention layer. During prefill it behaves like `KVCache`, writing into a
buffer allocated once for the prompt plus `--max-tokens`, rounded up to 64
positions. At the first one-token step the cache state becomes arrays only: the
key and value buffers and the write position. The compiled step writes the new
key and value at that position, masks attention to the positions written so
far, and advances the position, all as array operations, so the same compiled
program serves every token. Prefill and batches run interpreted. When the
buffer is full, one interpreted step grows it by 256 positions and decode is
compiled again for the larger buffer.

A compiled step rewrites and attends over the whole buffer for each token, so
its attention cost follows the buffer capacity.

`--compile-model` needs resident mode: the streaming routed MLP copies the
router's expert IDs to the host to manage the expert cache, which a compiled
function cannot do.

MLX compilation is lazy. The first inference run includes JIT compilation for
the shapes it encounters, so its timing contains both compilation and
execution. Later `--runs` in the same process reuse those compiled programs.

## MLX-LM and the adapter

MLX-LM supplies the model classes (Mamba, attention, routers, normalization,
shared experts), their caches, the tokenizer and chat template, sampling and
the generation loop. The loader gets a checkpoint's model class from MLX-LM
(`_get_classes`) and chains to that class's sanitizer for checkpoint layout
work: key names, convolution axes and norm offsets.

The adapter supplies:

- The ModelOpt tensor layout. `weight_scale` becomes the NVFP4 block scales,
  `weight_scale_2` the per-tensor `global_scale`, and `input_scale` the
  optional activation scale.
- A dense NVFP4 linear with a per-tensor scale, run as a one-entry
  `gather_qmm` bank.
- Mixed precision per module from `hf_quant_config.json`: NVFP4, FP8 and BF16
  weights, and W4A4 or W4A16 for `--round-activations`.
- ModelOpt FP8 on MLX's `mxfp8` kernel. See [FP8 weights](#fp8-weights).
- CPU execution. `gather_qmm` accepts `global_scale` on Metal only, so on the
  CPU the adapter applies the scale after the matmul.
- The header-only checkpoint index, the range reader and the expert pools that
  make streaming possible.

`patches/mlx-lm-skip-final-lookahead.patch` stops MLX-LM's generation loop
from computing a token past `--max-tokens`.

## Reported data

Every run reports:

- `hits`, `misses`, and `evictions` for the expert pools.
- `bytes_read`, `useful_bytes`, and `reads` for checkpoint I/O. The difference
  between bytes read and useful bytes is the cost of coalescing nearby ranges.
- Prompt and generation token counts and throughput.
- Peak memory, model load time, run time, cumulative process time, finish
  reason, run number, and whether `--compile` or `--compile-model` was enabled.

`--expert-stats` resets the cache and I/O counters before each run and adds:

- `cold_misses` and `capacity_misses`.
- `experts_loaded`, the number of occupied layer cache slots at the end of the
  run.
- `unique_experts_accessed`, the number of distinct layer/expert pairs used by
  a streaming run.
- `generation_hits`, `generation_misses`, `generation_evictions`, and
  `generation_bytes_read` for a streaming run: the same counters restricted to
  the single-token steps, one per generated token.

## Scope

| Model type | Runs |
|---|---|
| `nemotron_h` | dense, MoE and mixed checkpoints |
| `nemotron_h_omni` (Nemotron 3.5 Super VL) | the language model: `llm_config` and the `language_model.` tensors |
| `qwen3_5_moe` | the language model; three expert projections with SwiGLU |
| `llama`, `qwen2` | dense checkpoints |

Quantization metadata is `NVFP4`, `MIXED_PRECISION` or `FP8`; routed experts
use the NVFP4 tensor layout. `--round-activations` rounds activations for
modules whose metadata is `NVFP4`.
