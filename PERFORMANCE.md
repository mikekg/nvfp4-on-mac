# Performance

| Setup |  |
|---|---|
| Machine | Apple M3 Pro, 38.65 GB (36 GiB) unified memory |
| OS | macOS 26.7.1 |
| MLX | 0.32.5 |
| mlx-lm | `3c5fda5` |
| nvfp4-stream | `00b6887` |
| Backend | Metal |
| Prompt | `Write a 500-word essay about the beauty of Austria and its capital city.` (34 prompt tokens) |
| Generated tokens | 500 |
| Sampling | temperature 0 |
| Activations | not rounded (default) |

Both models are measured the same way. After a warm-up process, each mode
runs as one process of three runs per round. There are as many rounds as
modes, and the order of the modes rotates each round. Speed figures are the
median over the runs that follow the first run of a process. Expert-cache
figures are the median over the first runs, which start with an empty cache.

| Mode | Flag | What is compiled with `mx.compile` |
|---|---|---|
| Eager | none | Nothing |
| Expert compiled | `--compile` | The NVFP4 routed-expert computation |
| Full compiled | `--compile-model` | The complete one-token decode step (Nemotron-H with all experts in memory) |

GB is 10^9 bytes and MB is 10^6 bytes. tok/sec is tokens per second. An
expert is one routed expert of one layer: its NVFP4 projection weights and
scales. Top-k is the number of experts the router selects per token in each
MoE layer.

## Nemotron 3 Nano 30B: all experts in memory

`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`, resident expert mode.

| Model |  |
|---|---|
| Checkpoint | 19.34 GB |
| Routed experts | 16.52 GB (85% of the checkpoint) |
| MoE layers | 23 |
| Experts per layer | 128 |
| Experts in the model | 2,944, 5.61 MB each |
| Top-k | 6 of 128 per layer (4.7%) |

### Speed and memory

| Mode | Generation, median of 6 runs | Generation, lowest to highest | Prompt, median | Peak memory | Load time |
|---|---|---|---|---|---|
| Eager | 39.66 tok/sec | 39.25 to 39.73 tok/sec | 95.74 tok/sec | 20.07 GB | 6.5 sec |
| Expert compiled | 39.19 tok/sec | 38.96 to 39.94 tok/sec | 92.91 tok/sec | 20.07 GB | 6.6 sec |
| Full compiled | 39.56 tok/sec | 33.46 to 39.83 tok/sec | 94.00 tok/sec | 20.07 GB | 6.6 sec |

All 27 runs generated the same text.

The first run of a process:

| Mode | Generation, median | Prompt, median |
|---|---|---|
| Eager | 39.18 tok/sec | 33.61 tok/sec |
| Expert compiled | 38.85 tok/sec | 30.44 tok/sec |
| Full compiled | 39.52 tok/sec | 30.79 tok/sec |

### Experts per generated token

| Per generated token | Experts | Expert weights |
|---|---|---|
| Selected in one layer (top-k) | 6 | 33.7 MB |
| Selected in all 23 layers | 138 | 0.77 GB |
| Loaded from the checkpoint | 0 | 0 GB |

All 2,944 experts (16.52 GB) are loaded once at startup. A run has
no expert-cache activity: 0 hits, 0 misses, 0 evictions.

## Nemotron 3 Super 120B: experts streamed from the checkpoint

`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`, streaming expert mode,
`--expert-budget-gib 8`. Full compiled mode needs all experts in memory, so
this model has two modes.

| Model |  |
|---|---|
| Checkpoint | 80.30 GB |
| Routed experts | 63.42 GB (79% of the checkpoint) |
| MoE layers | 40 |
| Experts per layer | 512 |
| Experts in the model | 20,480, 3.10 MB each |
| Top-k | 22 of 512 per layer (4.3%) |

| Expert cache |  |
|---|---|
| Budget | 8 GiB (8.59 GB) |
| Slots per layer | 69 of 512 experts (13.5%), 3.1 times top-k |
| Experts in memory | 2,760 of 20,480, 8.55 GB |
| Prefill chunk | 3 tokens |

### Speed and memory

| Mode | Generation, median of 4 runs | Generation, lowest to highest | Prompt, median | Peak memory | Load time |
|---|---|---|---|---|---|
| Eager | 1.84 tok/sec | 1.82 to 1.87 tok/sec | 2.49 tok/sec | 24.88 GB | 5.8 sec |
| Expert compiled | 1.78 tok/sec | 1.71 to 1.84 tok/sec | 2.32 tok/sec | 24.88 GB | 6.3 sec |

All 12 runs generated the same text.

The first run of a process:

| Mode | Generation, median | Prompt, median |
|---|---|---|
| Eager | 1.75 tok/sec | 1.82 tok/sec |
| Expert compiled | 1.76 tok/sec | 1.41 tok/sec |

### Expert cache per generated token, relative to top-k

First run of a process: the cache starts empty.

Each generated token selects top-k 22 experts in each of the 40 layers:
880 experts, 2.73 GB of expert weights.

| Per generated token | Eager | Expert compiled |
|---|---|---|
| Found in the cache, per layer | 11.5 of 22 (52.4%) | 11.5 of 22 (52.4%) |
| Found in the cache, all 40 layers | 461 | 461 |
| Loaded from the checkpoint, per layer | 10.5 of 22 (47.6%) | 10.5 of 22 (47.6%) |
| Loaded from the checkpoint, all 40 layers | 419 | 419 |
| Evicted, per layer | 10.5 of 22 (47.6%) | 10.5 of 22 (47.6%) |
| Evicted, all 40 layers | 419 | 419 |
| Read from the checkpoint, per layer | 32.4 MB | 32.4 MB |
| Read from the checkpoint, all 40 layers | 1.30 GB | 1.30 GB |
| Time | 0.57 sec | 0.57 sec |

### Expert cache over a run

First run of a process: the cache starts empty. One run is 34 prompt
tokens and 500 generated tokens.

| Per run | Eager | Expert compiled |
|---|---|---|
| Hits: selected expert already in the cache | 238,517 | 238,517 |
| Misses: expert loaded from the checkpoint | 222,525 | 222,525 |
| Cold misses: first load of that expert | 19,185 (8.6% of misses) | 19,185 (8.6% of misses) |
| Capacity misses: expert was evicted and is loaded again | 203,340 (91.4% of misses) | 203,340 (91.4% of misses) |
| Evictions | 219,765 | 219,765 |
| Distinct experts selected | 19,185 of 20,480 (93.7%) | 19,185 of 20,480 (93.7%) |
| Read from the checkpoint | 689.19 GB | 689.19 GB |
| Read from the checkpoint, in units of all routed experts | 10.9 times | 10.9 times |
| Read calls | 458,601 | 458,601 |
| Run time | 306.6 sec | 312.0 sec |

## Reproduce

```sh
# Nano 30B: eager, expert compiled, full compiled
make run               MODEL_DIR=<Nano 30B checkpoint> RERUN_INTERPRETED=3
make run-compile       MODEL_DIR=<Nano 30B checkpoint> RERUN_COMPILED=3
make run-compile-model MODEL_DIR=<Nano 30B checkpoint> RERUN_COMPILED=3

# Super 120B: eager, expert compiled
make run         MODEL_DIR=<Super 120B checkpoint> RERUN_INTERPRETED=3
make run-compile MODEL_DIR=<Super 120B checkpoint> RERUN_COMPILED=3
```

Each target prints the run statistics and writes them to
`interpreted-runs.json`, `compile-runs.json` or `compile-model-runs.json`.
