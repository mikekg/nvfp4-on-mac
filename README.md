# Run Nemotron models on a Mac

`nvfp4-stream` runs Nemotron ModelOpt (and a few other) models locally on an
Apple Silicon Mac, directly from the compressed tensors published on Hugging
Face.

NVFP4 checkpoints:

- [Nemotron 3.5 Lightning 30B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)
- [Nemotron 3.5 Super VL 120B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4) (its language model)
- [Nemotron 3.5 Bolt 74B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) (its language model; 2-bit IQ2_XXS experts with NVFP4); see [Nemotron 3.5 Bolt](#nemotron-35-bolt)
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

## Nemotron 3.5 Bolt

```sh
make test MODEL_ID=nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB
```

Nemotron 3.5 Bolt 74B-A9B is NVIDIA's vision-language model for 24 GB of
memory, compressed from Nemotron 3.5 Super VL 120B-A12B to 2-bit IQ2_XXS
experts: see the
[model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB),
the [technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-Technical-Report.pdf)
and the [technical blog](https://research.nvidia.com/labs/nemotron/Nemotron-3.5-Bolt-24GB/).
The adapter runs its experts and its one-token MoE and Mamba steps on the
Metal kernels of
[txgsync's model file](https://huggingface.co/txgsync/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-MLX)
`nemotron_bolt.py`, which make downloads to `third_party/`.

### Credits

- The Metal kernels that run Nemotron 3.5 Bolt here are txgsync's work: the
  IQ2_XXS and NVFP4 layers and the fused one-token MoE and Mamba steps of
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

[OPTIONS.md](OPTIONS.md) lists the options.

## GSM8K accuracy

```sh
make gsm8k
```

Five-shot GSM8K with [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness);
scores are in [PERFORMANCE.md](PERFORMANCE.md).
