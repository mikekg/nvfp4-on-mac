# System design

## Why expert streaming works

Nemotron-H checkpoints combine Mamba and attention sequence-mixing layers with
dense or mixture-of-experts (MoE) feed-forward layers. In an MoE model, most
of the weight bytes are in expert feed-forward networks. Each MoE layer has
many experts, but a router selects only the top-K experts needed for each
token. The other experts do no work for that token.

This divides the model into two kinds of data:

- Common weights are needed continuously: embeddings, attention, routers,
  normalization, and output layers. They remain in unified memory.
- Routed expert weights are needed only when selected. They can be kept in a
  bounded memory cache and reloaded from the original checkpoint on demand.

The KV cache, current activations, and MLX working memory also remain in
unified memory. Streaming reduces expert-weight residency; it does not remove
those other memory costs.

## Streaming inference flow

Before inference, `ModelOptIndex` reads the checkpoint configuration and
safetensors headers. It records the file and byte range of every expert tensor
without loading the tensor data. mlx-lm then loads the common model weights.
The index validates each layer's expert layout once and records its projection
formats; loading and computation reuse that metadata.

Each MoE layer receives an `ExpertPool`: a fixed number of memory slots used as
that layer's expert cache. One slot holds one expert's NVFP4 projection
weights and scales: `up_proj` and `down_proj`, and `gate_proj` for Qwen. Pools
are independent because expert 10 in one layer has different weights from
expert 10 in another layer.

Inference then follows this path:

1. Prefill begins by processing a chunk of prompt tokens.
2. At each MoE layer, the router selects top-K expert IDs for those tokens.
3. The layer's pool checks which selected experts are already cached.
4. Missing experts are read from their original safetensors byte ranges and
   copied into cache slots in unified memory.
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
Knowledge of previously seen experts persists across runs solely to preserve
that classification. Resetting statistics does not flush the cache.

`ExpertReader` performs the reload directly from the original checkpoint. It
groups nearby tensor ranges into larger reads and uses `--workers` reader
threads for independent ranges. The fill is synchronous: expert computation
waits until the selected experts are in their slots. There is currently no
prefetch or overlap between file I/O and expert computation.

`--expert-budget-gib` is the total expert-cache budget across all MoE layers.
It determines one common slot count per layer, and must provide at least top-K
slots in every layer.

## Resident mode

Resident mode has enough memory for every expert. At startup, it loads every
expert's weights and scales into a complete bank of arrays for each MoE layer
and calls `mx.eval` so those arrays are materialized before inference. The
checkpoint files are then closed.

The arrays are indexed by expert ID: expert 347 is stored at index 347. When
the router selects experts 17 and 347, the NVFP4 computation reads indices 17
and 347 directly. By contrast, a streaming cache might currently store expert
347 in slot 12 and must look up that mapping first.

This direct resident path avoids copying router IDs from Metal to the host,
checking the cache, updating the LRU, remapping IDs, evicting experts, or
reading checkpoint data. Those checks can disrupt the inference hot path even
when every requested expert is already cached.

`auto` selects resident mode when the checkpoint source bytes fit within 75%
of physical memory minus 4 GiB; otherwise it selects streaming.
For checkpoints with routed experts, `--expert-mode resident` and
`--expert-mode stream` override that choice.

## Dense-only checkpoints

A Nemotron-H or Llama checkpoint with no routed experts has nothing to cache or
stream. All weights are loaded into unified memory, so the runtime reports
resident mode and builds no `ExpertPool` objects. The loader keeps NVFP4 and
FP8 weights packed and leaves BF16 weights unchanged.

Expert-cache budgets, workers, and statistics have no work to perform for a
dense-only checkpoint. `--compile` compiles only routed-expert computation, so
dense-only runs report it as disabled. `--compile-model` applies to dense
Nemotron-H checkpoints as well.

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

`--compile` compiles only the numerical NVFP4 expert computation. Routing,
cache management, reloads, remapping, and statistics stay outside the compiled
function. Cache slots are fixed MLX tensors, so their contents can change
without rebuilding the compiled function.

`--compile-model` compiles the complete one-token decode step of a Nemotron-H
model in resident expert mode. It replaces `--compile`. Two properties of the
stock model decide what it has to change:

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
program serves every token. The step falls back to the interpreted model for
prefill and for a batch. When the buffer is full, one interpreted step grows it
by 256 positions and decode is compiled again for the larger buffer.

A compiled step rewrites and attends over the whole buffer for each token, so
its attention cost follows the buffer capacity, not the number of tokens
written.

Streaming mode cannot use `--compile-model`: its routed MLP copies the router's
expert IDs to the host to manage the expert cache and read missing experts, and
that cannot run inside a compiled function. Resident mode has no such step.

MLX compilation is lazy. The first inference run includes JIT compilation for
the shapes it encounters, so its timing contains both compilation and
execution. Later `--runs` in the same process reuse those compiled programs.
Running at least twice makes the distinction visible: run 1 reports cold-JIT
performance, while run 2 reports warmed compiled inference for the same
shapes. The model and expert pools remain loaded between those runs.

## What MLX-LM provides

The adapter runs on unmodified MLX-LM model code. MLX-LM supplies the model
classes (Mamba, attention, routers, normalization, shared experts), their
caches, the tokenizer and chat template, sampling and the generation loop. The
loader asks MLX-LM for the model class of a checkpoint (`_get_classes`), so it
does not depend on where MLX-LM keeps a model's modules, and it chains to that
class's own sanitizer for checkpoint layout work: key names, convolution axes,
norm offsets and heads the model does not run.

The adapter adds what MLX-LM does not have for these checkpoints:

- The ModelOpt tensor layout. `weight_scale` becomes the NVFP4 block scales,
  `weight_scale_2` the per-tensor `global_scale`, and `input_scale` the
  optional activation scale. MLX-LM maps this layout for some model families,
  not for Llama, Nemotron-H or Qwen3.5/3.6.
- A dense NVFP4 linear with a per-tensor scale. MLX's `QuantizedLinear` has no
  `global_scale`; the adapter runs a static weight as a one-entry
  `gather_qmm` bank.
- Mixed precision per module from `hf_quant_config.json`: NVFP4 packed, FP8
  packed, BF16 unchanged, and W4A4 against W4A16 for `--round-activations`.
- ModelOpt FP8 on MLX's `mxfp8` kernel. See [FP8 weights](#fp8-weights).
- CPU execution. `gather_qmm` accepts `global_scale` on Metal only, so on the
  CPU the adapter applies the scale after the matmul.
- The header-only checkpoint index, the range reader and the expert pools that
  make streaming possible.

The loader passes `quantization_config: None` to MLX-LM. MLX-LM otherwise
applies its own quantization handling to these checkpoints and stops, either on
the `hf_quant_config.json` layout (`KeyError: 'quant_method'`) or on
`MIXED_PRECISION`.

One small patch to MLX-LM remains, `patches/mlx-lm-skip-final-lookahead.patch`.
MLX-LM's generation loop computes one token past `--max-tokens` and discards
it; in streaming mode that extra step reads experts from disk for nothing.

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
  the single-token steps. MLX-LM runs exactly one single-token step per
  generated token, each selecting top-K experts in every MoE layer, so these
  divide by the generated token count without remainder effects from prefill
  chunks.

Resident mode reports all experts loaded and zero inference-time cache
activity. It omits `unique_experts_accessed` because resident inference does
not copy router results to the host merely to collect statistics.

Dense-only runs report zero expert and `ExpertReader` I/O activity because
neither subsystem exists; those zeros do not mean the checkpoint was not
loaded.

## Scope

The loader supports dense, MoE, and mixed `model_type=nemotron_h` checkpoints,
plus dense `model_type=llama` and `model_type=qwen2` checkpoints. Metadata may
declare `NVFP4`, `MIXED_PRECISION`, or `FP8`; routed experts must use the NVFP4 tensor layout.
Static FP8 weights stay packed, or are expanded to BF16 once while loading
with `--no-fp8-kernels`, and BF16 weights retain their checkpoint dtype. The
loader reads checkpoint shards in place and never rewrites the checkpoint.

NVIDIA's `qwen3_5_moe` NVFP4 export is supported for text generation. Its
three expert projections use SwiGLU and the same cache and disk reader.

A vision-language checkpoint (`model_type=nemotron_h_omni`, Nemotron 3.5 Super
VL) is supported for text generation. Its language model is a `nemotron_h`
model whose tensors and quantization entries carry a `language_model.` prefix
and whose config is the checkpoint's `llm_config`. The index drops the prefix
and every tensor outside it, so the loader, the expert cache and the disk
reader see a `nemotron_h` checkpoint. The vision tower and projector stay on
disk.

Activation rounding is off by default; `--round-activations` enables it for
modules whose metadata is `NVFP4`. Per-module `W4A16_NVFP4` metadata never
rounds activations, with or without the flag, and weights stay packed. A
`W4A16_NVFP4` layer may leave `input_scale` out, as the layers of Nemotron 3.5
Lightning do; the metadata names each expert projection or a layer's experts
as one entry. Qwen's attention, recurrent state, shared experts, and checkpoint
sanitization use MLX-LM.
