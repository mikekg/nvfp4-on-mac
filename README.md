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

`nvfp4_stream` reads Hugging Face safetensors directly for Nemotron-H and dense
Llama and Qwen2 checkpoints. It keeps NVFP4 and FP8 packed, and loads BF16
unchanged. It is not restricted to one specific model size.
NVIDIA's Qwen3.6-35B-A3B-NVFP4 export (`qwen3_5_moe`) uses the same expert
cache with SwiGLU and W4A16 computation; this adapter runs its text model.
NVIDIA's Nemotron 3.5 Super VL NVFP4 checkpoint (`nemotron_h_omni`) is a
vision-language model; this adapter runs its language model the same way as
Nemotron 3 Super 120B, and the vision tower stays on disk.
NVIDIA's Nemotron 3.5 Lightning 30B NVFP4 checkpoint (`nemotron_h`) runs the
same way as Nemotron 3 Nano 30B; its NVFP4 layers are W4A16 and carry no activation scale.
When the checkpoint fits in unified memory, all experts are loaded before
generation; larger models use an SSD-backed expert cache (Nemotron 3 Super 120B has 63 GB
of routed experts). No model file is rewritten, no weight is requantized. It
runs on the MLX Metal kernel's per-expert NVFP4 `global_scale` support from
[ml-explore/mlx#4458](https://github.com/ml-explore/mlx/pull/4458), included in
MLX 0.32.3. `make install` installs a release wheel. See [DESIGN.md](DESIGN.md)
for the loader, resident mode, and streaming expert-cache design, and
[PERFORMANCE.md](PERFORMANCE.md) for measured speed, memory and expert-cache
statistics.

## Prerequisites

- macOS on Apple Silicon (tested on an M3 Pro, 36 GB unified memory)
- Xcode Command Line Tools (`xcode-select --install`) — provides `git` and
  `make`; no local Metal compiler is needed for the MLX release wheel.
- [Homebrew](https://brew.sh)
- `make`, if for some reason it isn't already on your system (Xcode Command
  Line Tools normally provide it):
  ```sh
  brew install make
  ```
- Python 3.11+
- Free disk for the selected checkpoint (~19 GB for Nemotron 3 Nano, ~80 GB for Nemotron 3 Super)
- ~25 GB free unified memory to run it

## Install and run

```sh
git clone https://github.com/mikekg/nvfp4-on-mac.git
cd nvfp4-on-mac
make all
```

By default this runs Nemotron 3 Super 120B. `MODEL_ID` is an overridable
variable, so another NVFP4 checkpoint works the same way:

```sh
MODEL_ID=nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 make all
```

Dense Llama checkpoints use the same resident path:

```sh
MODEL_ID=nvidia/Llama-3.1-8B-Instruct-NVFP4 make all
```

Nemotron 3 Nano 30B is also `model_type: nemotron_h`, so the adapter reads its expert
layout the same way it reads Nemotron 3 Super's. On the tested 36 GB M3 Pro it runs fully
resident, using 20.07 GB peak memory and generating at 39.66 tokens/second.

`make all` installs MLX, mlx-lm and the adapter, applies the mlx-lm
final-lookahead patch, downloads the selected checkpoint if `MODEL_DIR` does
not hold one, asks the model for the capital of Austria as a sanity check, then
runs the two benchmarks below.

A checkpoint that is already on disk runs in place, with no download:

```sh
make test MODEL_DIR=~/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4
```

### mlx-lm version

The adapter runs on current mlx-lm. `make install` clones mlx-lm `main`; it was
tested with mlx-lm `3c5fda5` (2026-12-01, 0.32.3.dev) and MLX 0.32.5. To use
another revision, pass a commit, tag or branch when the clone is first made:

```sh
make install MLX_LM_REF=3c5fda5
```

An existing `mlx-lm/` clone is left as it is; update it with `git -C mlx-lm
pull`. mlx-lm needs Python 3.11 or later.

To run the benchmarks on their own:

```sh
make metal-bench   # 500-token essay, Metal (GPU) backend
make cpu-bench     # short capital-of-Austria prompt, CPU-only backend (CPU
                   # dequant is slow enough that a 500-token essay isn't practical)
```

Both print the run's stats block (tokens/sec, peak memory, load time) after
generation.

## Activation rounding

By default only the weights are NVFP4: activations stay in their working dtype
(bf16/fp16) and are multiplied against the packed 4-bit weights. To also round
activations to NVFP4 before each NVFP4 matmul, which matches NVFP4 activation
numerics, pass `--round-activations`, or `ROUND_ACTIVATIONS=1` to any make
target:

```sh
make test                         # weights NVFP4, activations unrounded (default)
make test ROUND_ACTIVATIONS=1     # activations rounded to NVFP4
```

Rounding only applies to modules whose checkpoint metadata is `NVFP4`.
`W4A16_NVFP4` modules never round. Rounding adds a quantize and dequantize pass
and gives no speedup on Metal. The run summary records `round_activations`.

## FP8 weights

FP8 weights stay packed at one byte per weight and run on MLX's FP8 (`mxfp8`)
matmul kernel. `--no-fp8-kernels`, or `NO_FP8_KERNELS=1` with any make target,
expands them to BF16 while loading instead, at two bytes per weight:

```sh
make test                      # FP8 weights packed (default)
make test NO_FP8_KERNELS=1     # FP8 weights expanded to BF16
```

The run summary records `fp8_kernels`.

## Whole-model compilation

`--compile` compiles the routed-expert computation only. `--compile-model`
compiles the complete one-token decode step (Mamba, attention, router and
experts) into one MLX program. It needs a Nemotron-H checkpoint that runs in
resident expert mode:

```sh
make test-compile-model MODEL_DIR=~/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4
```

Prefill stays interpreted. See [DESIGN.md](DESIGN.md#prefill-and-compilation)
for how the attention cache is made compilable.

## GSM8K accuracy

```sh
make gsm8k MODEL_DIR=~/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4
make gsm8k MODEL_DIR=<checkpoint> GSM8K_LIMIT=20   # the first 20 questions
```

`make gsm8k` scores the checkpoint on the 1,319 GSM8K test questions with
[lm-eval](https://github.com/EleutherAI/lm-evaluation-harness), which it
installs into the venv. The model is loaded once in this process through the
adapter, and lm-eval drives it through MLX-LM's lm-eval model class. The task
is the five-shot definition from
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX)
(`nvfp4_stream/tasks/gsm8k.yaml`): greedy decoding, up to 512 generated tokens,
the answer on the last line as `#### <number>`. Thinking is off. Questions run
one at a time. `ROUND_ACTIVATIONS=1` and `NO_FP8_KERNELS=1` apply as in the
other targets. A model with all experts in memory takes the prompt 512 tokens
at a time here, against 2,048 in `nvfp4-stream`; `nvfp4-eval --prefill-chunk`
changes it. Scores are in
[PERFORMANCE.md](PERFORMANCE.md#the-models-side-by-side).

It prints strict and flexible exact match and writes
`eval-results/gsm8k-<checkpoint>.json` and
`eval-results/gsm8k-<checkpoint>-samples.json`, which holds every prompt and
answer. The first run downloads the GSM8K dataset from Hugging Face.

Each answer is also saved as it is produced, in
`eval-results/gsm8k-<checkpoint>-answers_rank0.db`. A run that stops is
continued by running the same command again; the token counts and the time in
the report then cover only the questions answered by that last command. Delete
the file to score a checkpoint from the start.

## Tests

No checkpoint or download is needed:

```sh
make unit-test
```

It runs `tests/test_cli.py`, `tests/test_resident.py`
and `tests/test_compile_model.py` with the venv's Python. Each also runs on its
own, for example `.venv/bin/python tests/test_resident.py`. `make gsm8k` runs
`tests/test_evaluate.py` before it scores a checkpoint.

## Calling the CLI directly

The Makefile targets are thin wrappers around one command,
`nvfp4-stream`. There's no separate benchmark mode. Every run streams
generated text to stdout as it's produced. `--speed` adds one line with
prompt and generation tok/sec; `--verbose` prints a JSON stats block
(prompt/generation tok/sec, peak memory, load and total time):

```sh
.venv/bin/nvfp4-stream \
  --model models/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
  --device metal \
  --expert-budget-gib 8 \
  --prompt "Write a 500-word essay about the beauty of Austria and its capital city." \
  --max-tokens 500
```

Options:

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
| `--round-activations` | Round activations to NVFP4 before each NVFP4 matmul. Off by default: activations stay in their working dtype and only the weights are NVFP4 |
| `--fp8-kernels`, `--no-fp8-kernels` | Run FP8 weights packed on MLX's FP8 kernel (default), or expand them to BF16 while loading |
| `--runs N` | Sequential runs sharing one loaded model and expert cache; default `1` |

## Makefile targets

| Target | Does |
|---|---|
| `make download` / `make model` | Downloads `MODEL_ID` from Hugging Face into `MODEL_DIR` |
| `make install` | Creates a venv and installs release MLX, mlx-lm `main`, and this adapter |
| `make patch` | Applies the mlx-lm final-lookahead patch |
| `make unit-test` | Runs the offline tests; no checkpoint needed |
| `make test` | Asks the model for the capital of Austria |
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

Every target that runs the model installs first and downloads the checkpoint
only when `MODEL_DIR` holds none.

| Variable | Does |
|---|---|
| `MODEL_ID` | Hugging Face repository to download; default Nemotron 3 Super 120B |
| `MODEL_DIR` | Checkpoint directory to run; default `models/<name of MODEL_ID>` |
| `MLX_LM_REF` | mlx-lm revision for a fresh clone; default `main` |
| `ROUND_ACTIVATIONS` | `1` passes `--round-activations` |
| `NO_FP8_KERNELS` | `1` passes `--no-fp8-kernels` |
| `RERUN_INTERPRETED`, `RERUN_COMPILED` | Run counts for `run`, `run-compile` and `run-compile-model`; default `2` |
