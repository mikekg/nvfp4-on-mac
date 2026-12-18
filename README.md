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

## Install and run

```sh
git clone https://github.com/mikekg/nvfp4-on-mac.git
cd nvfp4-on-mac
make test
```

`make test` installs MLX, mlx-lm and the adapter, downloads Nemotron 3.5
Lightning 30B, runs the offline checks and asks the model for the capital of
Austria. `MODEL_ID=<Hugging Face repository>` or `MODEL_DIR=<directory>`
selects another checkpoint.

## Command line

```sh
.venv/bin/nvfp4-stream \
  --model models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
  --prompt "What is the capital of Austria?" --max-tokens 50 --speed
```

`nvfp4-stream --help` lists the options.

## GSM8K accuracy

```sh
make gsm8k
```

Five-shot GSM8K with [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness);
scores are in [PERFORMANCE.md](PERFORMANCE.md#the-models-side-by-side).
