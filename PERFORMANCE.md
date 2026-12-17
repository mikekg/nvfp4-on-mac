# Performance

| Setup |  |
|---|---|
| Machine | Apple M3 Pro, 38.65 GB (36 GiB) unified memory |
| Backend | Metal |
| Prompt | `Write a 500-word essay about the beauty of Austria and its capital city.` (34 prompt tokens) |
| Generated tokens | 500 |
| Sampling | temperature 0 |

After a warm-up process, each mode
runs as one process of three runs per round. There are as many rounds as
modes, and the order of the modes rotates each round. Speed figures are the
median over the runs that follow the first run of a process. Expert-cache
figures are the median over the first runs, which start with an empty cache.

| Mode | Flag | What is compiled with `mx.compile` |
|---|---|---|
| Eager | none | Nothing |
| Expert compiled | `--compile` | The NVFP4 routed-expert computation |
| Full compiled | `--compile-model` | The complete one-token decode step (all experts in memory) |

GB is 10^9 bytes and MB is 10^6 bytes. tok/sec is tokens per second. An
expert is one routed expert of one layer: its two projection matrices (NVFP4
weights and scales, or IQ2_XXS blocks in Nemotron 3.5 Bolt). Top-k is the number of experts
the router selects per token in each MoE layer. B is 10^9 parameters.

Expert weights read from disk are the bytes of routed-expert weights the
adapter reads from the checkpoint's files while it runs a prompt, because the
router selected an expert that was not in the expert cache. A model with all
experts in memory reads them once at startup.

## Nemotron 3 Nano 4B (FP8): no routed experts

`nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`. The model has no MoE layers.

| Model |  |
|---|---|
| Checkpoint | 5.27 GB |
| Parameters | 3.97 B (FP8 2.68 B, BF16 1.29 B) |
| Layers | 42 |

| Mode | Generation, median of 6 runs | Generation, lowest to highest | Prompt, median | Peak memory | Load time |
|---|---|---|---|---|---|
| Eager | 25.19 tok/sec | 23.79 to 25.43 tok/sec | 199.98 tok/sec | 5.66 GB | 0.8 sec |
| Full compiled | 25.16 tok/sec | 24.49 to 25.66 tok/sec | 199.75 tok/sec | 5.76 GB | 0.9 sec |

All 18 runs generated the same text.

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

All 2,944 experts (16.52 GB) are loaded once at startup.

## Nemotron 3.5 Lightning 30B: all experts in memory

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, resident expert mode.
The checkpoint's multi-token-prediction head (2.67 GB) is not loaded.

| Model |  |
|---|---|
| Checkpoint | 21.56 GB |
| Routed experts | 16.52 GB (77% of the checkpoint) |
| MoE layers | 23 |
| Experts per layer | 128 |
| Experts in the model | 2,944, 5.61 MB each |
| Top-k | 6 of 128 per layer (4.7%) |

| Mode | Generation, median of 6 runs | Generation, lowest to highest | Prompt, median | Peak memory | Load time |
|---|---|---|---|---|---|
| Eager | 41.47 tok/sec | 39.44 to 42.20 tok/sec | 106.51 tok/sec | 19.64 GB | 7.8 sec |
| Expert compiled | 41.22 tok/sec | 40.69 to 42.40 tok/sec | 109.47 tok/sec | 19.64 GB | 7.6 sec |
| Full compiled | 42.02 tok/sec | 41.70 to 43.04 tok/sec | 103.03 tok/sec | 19.64 GB | 7.6 sec |

All 27 runs generated the same text. The routed experts have the layout of
Nemotron 3 Nano 30B: each generated token selects 138 experts, 0.77 GB of
expert weights, and none is read from disk.

## Nemotron 3.5 Bolt 74B: all experts in memory

`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`, resident expert mode. Nemotron 3.5 Bolt is a
vision-language model. The adapter runs its language model. The vision tower
and projector stay in the checkpoint and take no memory. Nemotron 3.5 Bolt's routed experts
are IQ2_XXS and run on the imported Metal kernels, so expert compiled mode does
not apply and this model has two modes. In eager mode each MoE and Mamba block
runs its one-token step as one compiled function on the imported fused
kernels; full compiled mode compiles the whole decode step around them.

| Model |  |
|---|---|
| Checkpoint | 24.08 GB |
| Language model | 22.39 GB, 74.04 B parameters, 2.42 bits per parameter |
| Routed experts | 17.05 GB (76% of the language model), 66.14 B parameters, IQ2_XXS, 2.06 bits per parameter |
| Rest of the language model | 5.34 GB, 7.90 B parameters (NVFP4 4.38 B, IQ2_XXS 1.76 B, Q8_0 1.16 B, BF16 0.60 B) |
| Vision tower and projector | 1.68 GB, 0.84 B parameters, BF16, not loaded |
| MoE layers | 40 |
| Experts per layer | 240, 304, 368, 432 or 496 |
| Experts in the model | 13,824, 0.81 to 1.35 MB each |
| Top-k | 9 per layer (1.8% to 3.8%) |

### Speed and memory

| Mode | Generation, median of 4 runs | Generation, lowest to highest | Prompt, median | Peak memory | Load time |
|---|---|---|---|---|---|
| Eager | 21.66 tok/sec | 21.41 to 21.80 tok/sec | 48.37 tok/sec | 23.22 GB | 10.2 sec |
| Full compiled | 21.58 tok/sec | 21.48 to 21.80 tok/sec | 47.19 tok/sec | 23.22 GB | 9.5 sec |

All 12 runs generated the same text.

The first run of a process:

| Mode | Generation, median | Prompt, median |
|---|---|---|
| Eager | 21.65 tok/sec | 4.43 tok/sec |
| Full compiled | 21.49 tok/sec | 7.23 tok/sec |

Peak memory is 23.22 GB: the 22.39 GB language model and 0.82 GB of working memory.

### Experts per generated token

| Per generated token | Experts | Expert weights |
|---|---|---|
| Selected in one layer (top-k) | 9 | 7.3 to 12.2 MB |
| Selected in all 40 layers | 360 | 0.44 GB |
| Loaded from the checkpoint | 0 | 0 GB |

All 13,824 experts (17.05 GB) are loaded once at startup. A run has
no expert-cache activity: 0 hits, 0 misses, 0 evictions.

## Nemotron 3 Super 120B: experts streamed from the checkpoint

`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`, streaming expert mode,
`--expert-budget-gib 8`, `--no-fp8-kernels`.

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
| Expert weights read from disk, per layer | 32.4 MB | 32.4 MB |
| Expert weights read from disk, all 40 layers | 1.30 GB | 1.30 GB |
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
| Expert weights read from disk | 689.19 GB | 689.19 GB |
| Expert weights read from disk, in units of all routed experts | 10.9 times | 10.9 times |
| Read calls | 458,601 | 458,601 |
| Run time | 306.6 sec | 312.0 sec |

## Nemotron 3.5 Super VL 120B: experts streamed from the checkpoint

`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, streaming expert mode,
`--expert-budget-gib 8`. Nemotron 3.5 Super VL is a vision-language model. The
adapter runs its language model.

The language model has the same parameter count as Nemotron 3 Super 120B
(120.67 B, of which 112.74 B in routed experts) in 71.53 GB against 74.41 GB.

| Model |  |
|---|---|
| Checkpoint | 74.99 GB |
| Language model | 71.53 GB, 120.67 B parameters, 4.74 bits per parameter |
| Routed experts | 63.42 GB (89% of the language model), 112.74 B parameters, NVFP4 |
| Rest of the language model | 8.11 GB, 7.93 B parameters (FP8 5.21 B, NVFP4 1.76 B, BF16 0.96 B) |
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
| Eager | 2.42 tok/sec | 2.38 to 2.45 tok/sec | 2.59 tok/sec | 17.35 GB | 5.2 sec |
| Expert compiled | 2.37 tok/sec | 2.33 to 2.42 tok/sec | 2.62 tok/sec | 17.35 GB | 4.9 sec |

All 12 runs generated the same text.

The first run of a process:

| Mode | Generation, median | Prompt, median |
|---|---|---|
| Eager | 2.39 tok/sec | 2.59 tok/sec |
| Expert compiled | 2.39 tok/sec | 2.48 tok/sec |

Peak memory is 17.35 GB: the 8.11 GB of the language model
outside its routed experts, the 8.55 GB of experts in the cache and
0.68 GB of working memory.

### Expert cache per generated token, relative to top-k

First run of a process: the cache starts empty.

Each generated token selects top-k 22 experts in each of the 40 layers:
880 experts, 2.73 GB of expert weights.

| Per generated token | Eager | Expert compiled |
|---|---|---|
| Found in the cache, per layer | 13.2 of 22 (60.1%) | 13.2 of 22 (60.1%) |
| Found in the cache, all 40 layers | 529 | 529 |
| Loaded from the checkpoint, per layer | 8.8 of 22 (39.9%) | 8.8 of 22 (39.9%) |
| Loaded from the checkpoint, all 40 layers | 351 | 351 |
| Evicted, per layer | 8.8 of 22 (39.9%) | 8.8 of 22 (39.9%) |
| Evicted, all 40 layers | 351 | 351 |
| Expert weights read from disk, per layer | 27.2 MB | 27.2 MB |
| Expert weights read from disk, all 40 layers | 1.09 GB | 1.09 GB |
| Time | 0.42 sec | 0.42 sec |

### Expert cache over a run

First run of a process: the cache starts empty. One run is 34 prompt
tokens and 500 generated tokens.

| Per run | Eager | Expert compiled |
|---|---|---|
| Hits: selected expert already in the cache | 272,727 | 272,727 |
| Misses: expert loaded from the checkpoint | 188,530 | 188,530 |
| Cold misses: first load of that expert | 18,993 (10.1% of misses) | 18,993 (10.1% of misses) |
| Capacity misses: expert was evicted and is loaded again | 169,537 (89.9% of misses) | 169,537 (89.9% of misses) |
| Evictions | 185,770 | 185,770 |
| Distinct experts selected | 18,993 of 20,480 (92.7%) | 18,993 of 20,480 (92.7%) |
| Expert weights read from disk | 583.92 GB | 583.92 GB |
| Expert weights read from disk, in units of all routed experts | 9.2 times | 9.2 times |
| Read calls | 387,782 | 387,782 |
| Run time | 223.5 sec | 224.1 sec |

## The models side by side

Eager mode. Parameters and bytes are those of the model the adapter runs.

|  | Nemotron 3 Nano 4B (FP8) | Nemotron 3 Nano 30B | Nemotron 3.5 Lightning 30B | Nemotron 3.5 Bolt 74B | Nemotron 3.5 Super VL 120B | Nemotron 3 Super 120B |
|---|---|---|---|---|---|---|
| Parameters | 3.97 B | 31.58 B | 31.58 B | 74.04 B | 120.67 B | 120.67 B |
| Bytes of those parameters | 5.27 GB | 19.34 GB | 18.89 GB | 22.39 GB | 71.53 GB | 74.41 GB |
| Bits per parameter | 10.60 | 4.90 | 4.79 | 2.42 | 4.74 | 4.93 |
| Routed-expert format | n/a | NVFP4 | NVFP4 | IQ2_XXS | NVFP4 | NVFP4 |
| Routed experts | none | 16.52 GB | 16.52 GB | 17.05 GB | 63.42 GB | 63.42 GB |
| Routed experts in memory | n/a | all | all | all | 8.55 GB (13.5%) | 8.55 GB (13.5%) |
| Parameters used per generated token | 3.97 B | 3.58 B | 3.58 B | 9.59 B | 12.77 B | 12.77 B |
| Selected expert weights per generated token | n/a | 0.77 GB | 0.77 GB | 0.44 GB | 2.73 GB | 2.73 GB |
| Expert weights read from disk per generated token | 0 GB | 0 GB | 0 GB | 0 GB | 1.09 GB | 1.30 GB |
| Generation | 25.19 tok/sec | 39.66 tok/sec | 41.47 tok/sec | 21.66 tok/sec | 2.42 tok/sec | 1.84 tok/sec |
| Prompt | 199.98 tok/sec | 95.74 tok/sec | 106.51 tok/sec | 48.37 tok/sec | 2.59 tok/sec | 2.49 tok/sec |
| Peak memory | 5.66 GB | 20.07 GB | 19.64 GB | 23.22 GB | 17.35 GB | 24.88 GB |
| GSM8K, strict / flexible | n/a | 90.45% / 90.45% | 83.32% / 86.50% | 91.43% / 92.42% | n/a | n/a |

Nemotron 3.5 Bolt stores a parameter in 2.42 bits, Nemotron 3 Nano 30B in 4.90 bits, Nemotron 3.5 Super VL 120B in
4.74 bits and Nemotron 3 Super 120B in 4.93 bits. Nemotron 3.5 Bolt has 2.34 times the parameters of
Nemotron 3 Nano 30B in 1.16 times the bytes.

Nemotron 3.5 Bolt was compressed from Nemotron 3.5 Super VL 120B. Against that parent, Nemotron 3.5 Bolt
has 61% of the parameters in 31% of the bytes, uses 75% as many
parameters per generated token, and generates 9.0 times as many tokens per
second on this machine. It generates 11.8 times as many as Nemotron 3 Super 120B and 55%
as many as Nemotron 3 Nano 30B.

Nemotron 3 Nano 30B, Nemotron 3.5 Lightning 30B and Nemotron 3.5 Bolt hold every routed expert in
memory and read none from disk while they generate. The 63.42 GB of routed experts of Nemotron 3.5 Super VL 120B and Nemotron 3 Super 120B
exceed the machine's 38.65 GB of memory. Their expert cache holds 69 of the
512 experts of each layer, and a selected expert that is not in the cache is
read from the checkpoint: 1.09 GB and 1.30 GB of expert weights per generated
token.

## Experts per generated token

## Reported performance on other hardware

Published figures for the same models on other hardware. The GPU figures are
serving throughput under concurrent requests, so they are not comparable with
the single-request figures above.

Nemotron 3.5 Super VL, from the
[technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)
(Figure 10, Tables 24 and 25). The workload of the first four rows is 20 turns
with a 51,200-token shared prefix, 2,048 input tokens and 1,024 output tokens
per turn, served with vLLM. Throughput is the highest that keeps at least
50 tok/sec per user.

| Hardware | Weights | Configuration | Output throughput | Per user |
|---|---|---|---|---|
| Routed experts | 16.52 GB | 16.52 GB | 63.42 GB | 63.42 GB |
| In memory | all | all | 8.55 GB | 8.55 GB |
| Selected per token | 138, 0.77 GB | 138, 0.77 GB | 880, 2.73 GB | 880, 2.73 GB |
| Found in the cache | n/a | n/a | 60.1% | 52.4% |
| Read from disk per token | 0 GB | 0 GB | 1.09 GB | 1.30 GB |

The two 120B models hold 69 of the 512 experts of each layer in an 8 GiB
cache and read the others from the SSD as the router selects them. Nemotron 3
Super 120B ran with `--no-fp8-kernels`.

## Other hardware

Nemotron 3.5 Super VL on GPUs, serving concurrent requests with vLLM at 50
tok/sec or more per user, from NVIDIA's
[technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf):

| Hardware | Weights | Output throughput |
|---|---|---|
| H100 80GB | BF16 | 522 tok/sec per GPU |
| H100 80GB | NVFP4 | 970 tok/sec per GPU |
| GB200 | BF16 | 1,778 tok/sec per GPU |
| GB200 | NVFP4 | 4,324 tok/sec per GPU |

Nemotron 3.5 Bolt, one request at a time:

| Hardware | Runtime | Workload | Reported | Source |
|---|---|---|---|---|
| RTX Spark (Surface Laptop Ultra, 128 GB) | llama.cpp with the LiLiCorr drafter | AIPerf SPEED-Bench-Coding | 83.99 tok/sec | [NVIDIA technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-Technical-Report.pdf), Table 8 |
| Apple M4 Max, 128 GB | oMLX 0.7.1rc1, MLX 0.32.4 | short context | 59 to 60 tok/sec | [txgsync model card](https://huggingface.co/txgsync/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-MLX) |
| Apple M4 Max, 128 GB | oMLX 0.7.1rc1, MLX 0.32.4 | after a 34K-token prompt | 54 tok/sec | the same card |
| Apple M3 Pro, 36 GiB | this adapter | 34 prompt tokens, 500 generated | 21.66 tok/sec | measured above |

## Reproduce

```sh
make run               MODEL_DIR=<checkpoint>   # eager
make run-compile       MODEL_DIR=<checkpoint>   # --compile
make run-compile-model MODEL_DIR=<checkpoint>   # --compile-model
make gsm8k             MODEL_DIR=<checkpoint>
```
