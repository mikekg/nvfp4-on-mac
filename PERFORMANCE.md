# Performance

Measured on 2026-12-10 on one machine. Every run uses the Metal backend, the
prompt `Write a 500-word essay about the beauty of Austria and its capital
city.` (34 prompt tokens), 500 generated tokens, temperature 0, and no
`--round-activations`.

| System | |
|---|---|
| Machine | Apple M3 Pro, 38.65 GB (36 GiB) unified memory |
| OS | macOS 26.7.1 |
| MLX | 0.32.5 |

The three execution modes:

| Mode | Flag | What is compiled with `mx.compile` |
|---|---|---|
| Eager | none | Nothing |
| Expert compiled | `--compile` | The NVFP4 routed-expert computation |
| Full compiled | `--compile-model` | The complete one-token decode step (resident Nemotron-H only) |

Units: GB is 10^9 bytes and MB is 10^6 bytes. tok/sec is tokens per second.
An expert is one routed expert of one layer: its `up_proj` and `down_proj`
NVFP4 weights and scales. Top-k is the number of experts the router selects
per token in each MoE layer.

## Nemotron 3 Nano 30B, all experts in memory

`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`, resident expert mode, adapter
commit `a5a28c9`, mlx-lm `3c5fda5`.

| Model | |
|---|---|
| Checkpoint | 19.34 GB |
| Routed experts | 16.52 GB (85% of the checkpoint) |
| MoE layers | 23 |
| Experts per layer | 128 |
| Experts in the model | 2,944, 5.61 MB each |
| Top-k | 6 of 128 per layer (4.7%) |

### Speed and memory

Each mode ran in three processes of three runs each, with the order of the
modes rotated between rounds. Generation figures are the six runs that follow
the first run of a process.

| Mode | Generation, median | Generation, lowest to highest | Prompt, median | Peak memory | Load time |
|---|---|---|---|---|---|
| Eager | 38.46 tok/sec | 38.04 to 38.63 tok/sec | 93.5 tok/sec | 20.07 GB | 6.3 sec |
| Expert compiled | 38.30 tok/sec | 37.97 to 38.80 tok/sec | 93.7 tok/sec | 20.07 GB | 6.4 sec |
| Full compiled | 38.70 tok/sec | 38.46 to 38.99 tok/sec | 91.7 tok/sec | 20.07 GB | 6.5 sec |

The three modes differ by less than the spread inside each mode. All 27 runs
generated the same text.

The first run of a process:

| Mode | Generation, median of 3 | Prompt, median of 3 |
|---|---|---|
| Eager | 38.20 tok/sec | 35.9 tok/sec |
| Expert compiled | 38.34 tok/sec | 31.1 tok/sec |
| Full compiled | 38.52 tok/sec | 32.5 tok/sec |

### Expert use per token

| Per generated token | Experts | Expert weights |
|---|---|---|
| Selected in one layer | 6 (top-k) | 33.7 MB |
| Selected in all 23 layers | 138 | 0.77 GB |
| Loaded from the checkpoint | 0 | 0 GB |

All 2,944 experts (16.52 GB) are loaded once at startup, in 1,138 reads. There
is no expert cache activity during a run: 0 hits, 0 misses, 0 evictions.

## Nemotron 3 Super 120B, experts streamed from the checkpoint

`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`, streaming expert mode,
`--expert-budget-gib 8`, adapter commit `dba939f`, mlx-lm `a537041`. Full
compiled mode does not apply: it needs resident expert mode.

| Model | |
|---|---|
| Checkpoint | 80.30 GB |
| Routed experts | 63.42 GB (79% of the checkpoint) |
| MoE layers | 40 |
| Experts per layer | 512 |
| Experts in the model | 20,480, 3.10 MB each |
| Top-k | 22 of 512 per layer (4.3%) |

| Expert cache | |
|---|---|
| Budget | 8 GiB (8.59 GB) |
| Slots per layer | 69 of 512 experts (13.5%), 3.1 times top-k |
| Experts in memory | 2,760 of 20,480, 8.55 GB |
| Prefill chunk | 3 tokens |

### Speed and memory

Each mode ran as one process of two runs. The eager process ran first.

| Mode | Run | Generation | Prompt | Run time | Peak memory |
|---|---|---|---|---|---|
| Eager | 1 | 1.54 tok/sec | 0.54 tok/sec | 388.5 sec | 24.88 GB |
| Eager | 2 | 1.74 tok/sec | 2.30 tok/sec | 303.0 sec | 24.88 GB |
| Expert compiled | 1 | 1.80 tok/sec | 1.74 tok/sec | 299.4 sec | 24.88 GB |
| Expert compiled | 2 | 1.80 tok/sec | 2.32 tok/sec | 291.9 sec | 24.88 GB |

Run 2 against run 2, expert compiled generates 3.9% faster than eager. Run 1
is not a like-for-like comparison: the eager process was the first to read the
checkpoint. Both modes generated the same text in both runs.

On mlx-lm `3c5fda5` (adapter commit `a5a28c9`), one eager run of 100 tokens
generated at 1.84 tok/sec against 1.94 tok/sec on mlx-lm `a537041`, with the
same text.

### Expert cache, whole run

The counters cover the 34 prompt tokens and the 500 generated tokens. They are
the same for eager and expert compiled, because both select the same experts.

| Counter | Run 1 | Run 2 |
|---|---|---|
| Expert selections (hits + misses) | 461,042 | 461,042 |
| Hits: selected expert already in the cache | 238,517 (51.7%) | 238,879 (51.8%) |
| Misses: expert loaded from the checkpoint | 222,525 (48.3%) | 222,163 (48.2%) |
| Cold misses: first load of that expert in the process | 19,185 | 0 |
| Capacity misses: expert was evicted and is loaded again | 203,340 | 222,163 |
| Evictions | 219,765 | 222,163 |
| Distinct experts selected | 19,185 of 20,480 (93.7%) | 19,185 of 20,480 (93.7%) |
| Read from the checkpoint | 689.19 GB | 688.07 GB |
| Read calls | 458,601 | 458,015 |

Run 2 reads 688.07 GB, which is the 63.42 GB of routed experts 10.8 times
over.

### Per token and per layer, relative to top-k

Run 2. The shares are those of the whole run, applied to the selections of one
token.

| Per generated token | Experts in one layer | Experts in all 40 layers | Expert weights, all layers |
|---|---|---|---|
| Selected (top-k) | 22 | 880 | 2.73 GB |
| Found in the cache | 11.4 (51.8% of top-k) | 456 | 1.41 GB |
| Loaded from the checkpoint | 10.6 (48.2% of top-k) | 424 | 1.31 GB |
| Evicted | 10.6 | 424 | 1.31 GB |

One layer loads 32.8 MB per token. Dividing the run totals by the 500
generated tokens gives 444 loads and 1.38 GB per generated token; those totals
include the loads for the 34 prompt tokens.

### Reading

| Run 2 | Eager | Expert compiled |
|---|---|---|
| Read from the checkpoint | 688.07 GB | 688.07 GB |
| Read rate over the run | 2.27 GB/sec | 2.36 GB/sec |
| Time per generated token | 0.58 sec | 0.55 sec |
| Read calls per expert load | 2.06 | 2.06 |
| Bytes read beyond the experts needed | 0.12 GB (0.02%) | 0.12 GB (0.02%) |

## Reproduce

```sh
# Nano 30B: eager, expert compiled, full compiled
make run               MODEL_DIR=<Nano 30B checkpoint> RERUN_INTERPRETED=3
make run-compile       MODEL_DIR=<Nano 30B checkpoint> RERUN_COMPILED=3
make run-compile-model MODEL_DIR=<Nano 30B checkpoint> RERUN_COMPILED=3

# Super 120B: eager, expert compiled
make run         MODEL_DIR=<Super 120B checkpoint>
make run-compile MODEL_DIR=<Super 120B checkpoint>
```

The metrics are written to `interpreted-runs.json`, `compile-runs.json` and
`compile-model-runs.json`.
