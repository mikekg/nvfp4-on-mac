# Run NVFP4 models on a Mac

NVFP4 is an adaptive 4-bit floating point format, and it's fast becoming a
shared format across the AI community: hardware and software providers alike are
adopting and supporting it because it gets the best compression with the best
quality, thanks to adaptive per-block scaling. Nemotron 3 Super 120B is the
first model in the Nemotron 3 family pretrained natively in NVFP4, rather than
quantized down after the fact. I wanted to see it run on a Mac, with NVFP4
weights, with no requantizing, GGUF conversion or other preprocessing --
because that means you can run any NVFP4 model (subject to operator support)
on your Mac. nvfp4-stream runs the original
`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` NVFP4 checkpoint in the
ModelOpt layout
straight off disk on your Apple Silicon Mac. If you want to see NVFP4 running
on a GPU instead, including for free on the Colab T4 tier, see
[nvfp4-on-turing](https://github.com/mikekg/nvfp4-on-turing) for a Google Colab
version.

## What this is

`nvfp4_stream` runs ModelOpt checkpoints from Hugging Face on Apple Silicon
with MLX:

- Nemotron 3 Super 120B and Nemotron 3.5 Super VL 120B (its language model)
- Nemotron 3 Nano 30B, Nemotron 3.5 Lightning 30B and Nemotron 3 Nano 4B (FP8)
- Qwen3.6-35B-A3B-NVFP4 (its text model)
- Llama 3.1 8B in NVFP4, FP8 and BF16, and Qwen2.5

A checkpoint that fits in unified memory is loaded whole. A larger one keeps
its routed experts on the SSD and holds the most recently used ones in a
memory cache. [DESIGN.md](DESIGN.md) describes the loader and the expert
cache; [PERFORMANCE.md](PERFORMANCE.md) has the measured speed, memory and
GSM8K scores.

## Prerequisites

- An Apple Silicon Mac
- Xcode Command Line Tools, for `git` and `make`: `xcode-select --install`
- Python 3.11 or later: `brew install python`
- Disk for the checkpoint: 5 GB for Nemotron 3 Nano 4B (FP8), 19 GB for
  Nemotron 3 Nano 30B, 74 GB for Nemotron 3 Super 120B
- Memory: 5.7 GB to 24.9 GB at peak, by model; see
  [PERFORMANCE.md](PERFORMANCE.md#the-models-side-by-side)

## Install and run

```sh
git clone https://github.com/mikekg/nvfp4-on-mac.git
cd nvfp4-on-mac
make test
```

`make test` installs MLX, mlx-lm and the adapter, downloads the checkpoint,
runs the offline checks and asks the model for the capital of Austria. The
default checkpoint is Nemotron 3 Super 120B. To run another one, or one that
is already on disk:

```sh
make test MODEL_ID=nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4
make test MODEL_DIR=~/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4
```

## Command line

```sh
.venv/bin/nvfp4-stream \
  --model models/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
  --prompt "Write a 500-word essay about the beauty of Austria and its capital city." \
  --max-tokens 500 --speed
```

| Flag | Does |
|---|---|
| `-h`, `--help` | Show CLI help and exit |
| `--model DIR` | Local Hugging Face checkpoint directory (required) |
| `--prompt TEXT` | User message; default `Hello` |
| `--output FILE` | Write generated text; multiple runs add `-runN` to the name |
| `--stats-output FILE` | Write all run metrics as one JSON list |
| `--verbose` | Print the run summary and per-run statistics as JSON (default: off) |
| `--speed` | Print prompt and generation tok/sec on one line after the text |
| `--quiet-inference` | Suppress generated text |
| `--expert-stats` | Add per-run expert-cache cold/capacity misses and residency |
| `--max-tokens N` | Maximum generated tokens per run; default `1` |
| `--prefill-chunk N` | Tokens per prefill step; defaults to `2048` resident or slots divided by top-K streaming |
| `--expert-budget-gib GIB` | Total streaming expert-cache budget; default `8` GiB |
| `--expert-mode {auto,resident,stream}` | Select full residency, SSD streaming, or automatic memory-based selection |
| `--workers N` | Parallel checkpoint readers; default `6` |
| `--device {metal,cpu}` | MLX device; default `metal` |
| `--temp FLOAT` | Sampling temperature; default `0` |
| `--top-p FLOAT` | Nucleus-sampling probability; default `1` |
| `--raw-prompt` | Bypass the checkpoint chat template |
| `--trust-remote-code` | Allow Hugging Face remote code while loading |
| `--check-only` | Validate and summarize the checkpoint without loading the model |
| `--mlx-cache-gib GIB` | MLX cache limit; default `0.5` GiB |
| `--compile` | Compile NVFP4 expert compute with MLX |
| `--compile-model` | Compile the complete decode step with MLX. Nemotron-H in resident expert mode only; replaces `--compile` |
| `--round-activations` | Round activations to NVFP4 before each NVFP4 matmul |
| `--fp8-kernels`, `--no-fp8-kernels` | Run FP8 weights on MLX's FP8 kernel (default), or expand them to BF16 while loading |
| `--runs N` | Sequential runs sharing one loaded model and expert cache; default `1` |

## GSM8K accuracy

```sh
make gsm8k MODEL_DIR=~/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4
```

`make gsm8k` scores the checkpoint on the 1,319 GSM8K test questions with
[lm-eval](https://github.com/EleutherAI/lm-evaluation-harness): the five-shot
task from [InferenceX](https://github.com/SemiAnalysisAI/InferenceX), greedy
decoding, thinking off. It prints strict and flexible exact match and writes
the report and every answer to `eval-results/`. Running the same command again
continues a run that stopped.

## Makefile targets

| Target | Does |
|---|---|
| `make download` / `make model` | Downloads `MODEL_ID` from Hugging Face into `MODEL_DIR` |
| `make install` | Creates a venv and installs MLX, mlx-lm `main`, and this adapter |
| `make patch` | Applies the mlx-lm final-lookahead patch |
| `make unit-test` | Runs the offline tests; no checkpoint needed |
| `make test` | Runs the offline checks, then asks the model for the capital of Austria |
| `make test-compile` | Runs the same test with compiled expert compute |
| `make test-compile-model` | Runs the same test with the whole decode step compiled |
| `make run` | Runs the interpreted Metal essay `RERUN_INTERPRETED` times and writes the metrics to `interpreted-runs.json` |
| `make run-compile` | Runs the essay with `--compile` `RERUN_COMPILED` times and writes the metrics to `compile-runs.json` |
| `make run-compile-model` | Runs the essay with `--compile-model` `RERUN_COMPILED` times and writes the metrics to `compile-model-runs.json` |
| `make metal-bench` | Times a 500-token essay on Metal |
| `make cpu-bench` | Times the short capital-of-Austria prompt CPU-only |
| `make gsm8k` | Scores the checkpoint on five-shot GSM8K with lm-eval; `GSM8K_LIMIT=<n>` scores the first n questions |
| `make all` | Runs `test`, `metal-bench` and `cpu-bench` |
| `make clean` | Removes the venv |

| Variable | Does |
|---|---|
| `MODEL_ID` | Hugging Face repository to download; default Nemotron 3 Super 120B |
| `MODEL_DIR` | Checkpoint directory to run; default `models/<name of MODEL_ID>` |
| `MLX_LM_REF` | mlx-lm revision for a fresh clone; default `main` |
| `ROUND_ACTIVATIONS` | `1` passes `--round-activations` |
| `NO_FP8_KERNELS` | `1` passes `--no-fp8-kernels` |
| `RERUN_INTERPRETED`, `RERUN_COMPILED` | Run counts for `run`, `run-compile` and `run-compile-model`; default `2` |
