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

Other formats:

- [Nemotron 3 Nano 4B (FP8)](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8)
- Llama 3.1 8B ([FP8](https://huggingface.co/nvidia/Llama-3.1-8B-Instruct-FP8), [BF16](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct))
- [Qwen2.5 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (BF16)

NVFP4 is an adaptive 4-bit floating point format with per-block scaling. To
see it run on a GPU, including the free Colab T4 tier, see
[NVFP4 on Google Colab](https://colab.research.google.com/github/mikekg/nvfp4-on-turing/blob/main/nvfp4-turing-t4-colab.ipynb)
([repo](https://github.com/mikekg/nvfp4-on-turing)).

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

## Command line

```sh
.venv/bin/nvfp4-stream \
  --model models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
  --prompt "What is the capital of Austria?" --max-tokens 50 --speed
```

[OPTIONS.md](OPTIONS.md) lists the options.

## GSM8K accuracy

```sh
make gsm8k
```

Five-shot GSM8K with [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness);
scores are in [PERFORMANCE.md](PERFORMANCE.md).
