# Run Nemotron models on a Mac

`nvfp4-stream` runs Nemotron ModelOpt (and a few other) models locally on an
Apple Silicon Mac, directly from the compressed tensors published on Hugging
Face.

NVFP4 checkpoints:

- [Nemotron 3.5 Lightning 30B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)
- [Nemotron 3.5 Super VL 120B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4) (its language model)
- [Nemotron 3 Nano 30B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4)
- [Nemotron 3 Super 120B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4)
- [Qwen3.6 35B](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) (its language model)
- [Llama 3.1 8B](https://huggingface.co/nvidia/Llama-3.1-8B-Instruct-NVFP4)

- Nemotron 3 Super 120B and Nemotron 3.5 Super VL 120B (its language model)
- Nemotron 3 Nano 30B, Nemotron 3.5 Lightning 30B and Nemotron 3 Nano 4B (FP8)
- Nemotron 3.5 Bolt 74B (its language model); see [Nemotron 3.5 Bolt](#nemotron-35-bolt)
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

## Install and run

```sh
git clone https://github.com/mikekg/nvfp4-on-mac.git
cd nvfp4-on-mac
make test
```

`make test` installs MLX, MLX-LM and the adapter, downloads Nemotron 3.5
Lightning 30B, runs the offline checks and asks the model for the capital of
Austria. `MODEL_ID=<Hugging Face repository>` or `MODEL_DIR=<directory>`
selects another checkpoint.

## Nemotron 3.5 Bolt

Nemotron 3.5 Bolt 74B-A9B is NVIDIA's vision-language model for local use in
24 GB of memory, compressed from Nemotron 3.5 Super VL 120B-A12B. NVIDIA
describes the model and how it was made in the
[model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB),
the [technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-Technical-Report.pdf)
and the [technical blog](https://research.nvidia.com/labs/nemotron/Nemotron-3.5-Bolt-24GB/).
The compression has two parts:

- [Star Elastic](https://arxiv.org/pdf/2605.07182), a router-guided
  architecture search with knowledge distillation, selects the number of
  routed experts and the MoE width of each layer and lowers top-k from 22 to 9.
- The routed and shared experts are quantized to 2-bit IQ2_XXS (2.0625 bits
  per parameter, a [ggml](http://ggml.org) format) with quantization-aware
  distillation ([QAD](https://arxiv.org/pdf/2601.20088)) in
  [ModelOpt](https://github.com/NVIDIA/Model-Optimizer). The Mamba projections
  are NVFP4, and the attention, latent projection and output layers are Q8_0.

To run `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`:

```sh
make test MODEL_ID=nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB
```

Its routed and shared experts are 2-bit GGUF IQ2_XXS. The adapter runs them on
the IQ2_XXS layers and Metal kernels
of [txgsync's model file](https://huggingface.co/txgsync/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-MLX)
`nemotron_bolt.py`. The same file's fused kernels run each MoE and Mamba block
when one token of one sequence is generated: the block's norm output, its
weights and the residual go through three or four Metal kernels in place of
MLX's separate operations. For a Nemotron 3.5 Bolt checkpoint, make downloads
the file to `third_party/nemotron_bolt.py` and passes `--model-file`.
`BOLT_FILE_REV` selects a revision of the file.

### Credits

- The Metal kernels that run Nemotron 3.5 Bolt here are txgsync's work: the IQ2_XXS and
  NVFP4 layers and the fused one-token MoE and Mamba steps of
  `nemotron_bolt.py` (Apache-2.0 and MIT), published in
  [txgsync/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-MLX](https://huggingface.co/txgsync/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-MLX).
- That file credits its sources: the IQ2_XXS grid table is llama.cpp's
  `iq2xxs_grid` (MIT, the ggml authors), its model classes are adapted from
  [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) (MIT, Prince Canuma), and its
  kernel design follows the GGUF kernels of Splash and llama.cpp.
- The model is NVIDIA's, under the
  [OpenMDW-1.1](https://openmdw.ai/license/1-1/) license.


## Command line

```sh
.venv/bin/nvfp4-stream \
  --model models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
  --prompt "What is the capital of Austria?" --max-tokens 50 --speed
```

| Flag | Does |
|---|---|
| `-h`, `--help` | Show CLI help and exit |
| `--model DIR` | Local Hugging Face checkpoint directory (required) |
| `--prompt TEXT` | User message; default `Hello` |
| `--output FILE` | Write generated text; multiple runs add `-runN` to the name |
| `--stats-output FILE` | Write all run metrics as one JSON list |
| `--verbose` | Print the run summary and per-run statistics as JSON |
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
| `--model-file FILE` | Nemotron 3.5 Bolt: path to txgsync's `nemotron_bolt.py`; default: the file `nvfp4_stream/model_files.json` names for the model |
| `--check-only` | Validate and summarize the checkpoint without loading the model |
| `--mlx-cache-gib GIB` | MLX cache limit; default `0.5` GiB |
| `--compile` | Compile NVFP4 expert compute with MLX |
| `--compile-model` | Compile the complete decode step with MLX |
| `--round-activations` | Round activations to NVFP4 before each NVFP4 matmul |
| `--no-fp8-kernels` | Expand FP8 weights to BF16 while loading |
| `--runs N` | Sequential runs sharing one loaded model and expert cache; default `1` |

## GSM8K accuracy

```sh
make gsm8k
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
| `make install` | Creates a venv and installs MLX, mlx-lm `main`, mlx-vlm, and this adapter |
| `make patch` | Applies the mlx-lm final-lookahead patch |
| `make unit-test` | Runs the offline tests; no checkpoint needed |
| `make test-bolt` | Checks the Nemotron 3.5 Bolt layout on a small generated checkpoint; downloads `nemotron_bolt.py` |
| `make test` | Runs the offline checks, then asks the model for the capital of Austria |
| `make test-compile` | Runs the same test with compiled expert compute |
| `make test-compile-model` | Runs the same test with the whole decode step compiled |
| `make run` | Runs the essay and writes the metrics to `interpreted-runs.json` |
| `make run-compile` | Runs the essay with `--compile` and writes the metrics to `compile-runs.json` |
| `make run-compile-model` | Runs the essay with `--compile-model` and writes the metrics to `compile-model-runs.json` |
| `make metal-bench` | Times a 500-token essay on Metal |
| `make cpu-bench` | Times the short capital-of-Austria prompt CPU-only |
| `make gsm8k` | Scores the checkpoint on five-shot GSM8K with lm-eval; `GSM8K_LIMIT=<n>` scores the first n questions |
| `make all` | Runs `test`, `metal-bench` and `cpu-bench` |
| `make clean` | Removes the venv |

| Variable | Does |
|---|---|
| `MODEL_ID` | Hugging Face repository to download; default Nemotron 3.5 Lightning 30B |
| `MODEL_DIR` | Checkpoint directory to run; default `models/<name of MODEL_ID>` |
| `ROUND_ACTIVATIONS` | `1` passes `--round-activations` |
| `NO_FP8_KERNELS` | `1` passes `--no-fp8-kernels` |
| `BOLT_FILE_REPO`, `BOLT_FILE_REV` | Hugging Face repository and revision of `nemotron_bolt.py`; default revision `main` |
| `RERUN_INTERPRETED`, `RERUN_COMPILED` | Run counts for `run`, `run-compile` and `run-compile-model`; default `2` |
