# Performance

Apple M3 Pro, 36 GiB unified memory, Metal. One request: a 34-token prompt,
500 generated tokens, temperature 0. Figures are medians over repeated runs.
GB is 10^9 bytes; B is 10^9 parameters.

|  | Nemotron 3 Nano 4B (FP8) | Nemotron 3 Nano 30B | Nemotron 3.5 Lightning 30B | Nemotron 3.5 Bolt 74B | Nemotron 3.5 Super VL 120B | Nemotron 3 Super 120B |
|---|---|---|---|---|---|---|
| Parameters | 3.97 B | 31.58 B | 31.58 B | 74.04 B | 120.67 B | 120.67 B |
| Size | 5.27 GB | 19.34 GB | 18.89 GB | 22.39 GB | 71.53 GB | 74.41 GB |
| Bits per parameter | 10.60 | 4.90 | 4.79 | 2.42 | 4.74 | 4.93 |
| Generation | 25.19 tok/sec | 39.66 tok/sec | 41.47 tok/sec | 21.66 tok/sec | 2.42 tok/sec | 1.84 tok/sec |
| Prompt | 199.98 tok/sec | 95.74 tok/sec | 106.51 tok/sec | 48.37 tok/sec | 2.59 tok/sec | 2.49 tok/sec |
| Peak memory | 5.66 GB | 20.07 GB | 19.64 GB | 23.22 GB | 17.35 GB | 24.88 GB |
| GSM8K, strict / flexible | n/a | 90.45% / 90.45% | 83.32% / 86.50% | 91.43% / 92.42% | n/a | n/a |

Nemotron 3 Super 120B ran with `--no-fp8-kernels`.

## Experts per generated token

|  | Nemotron 3 Nano 30B | Nemotron 3.5 Lightning 30B | Nemotron 3.5 Bolt 74B | Nemotron 3.5 Super VL 120B | Nemotron 3 Super 120B |
|---|---|---|---|---|---|
| Routed experts | 16.52 GB | 16.52 GB | 17.05 GB | 63.42 GB | 63.42 GB |
| In memory | all | all | all | 8.55 GB | 8.55 GB |
| Selected per token | 138, 0.77 GB | 138, 0.77 GB | 360, 0.44 GB | 880, 2.73 GB | 880, 2.73 GB |
| Found in the cache | n/a | n/a | n/a | 60.1% | 52.4% |
| Read from disk per token | 0 GB | 0 GB | 0 GB | 1.09 GB | 1.30 GB |

The two 120B models hold 69 of the 512 experts of each layer in an 8 GiB
cache and read the others from the SSD as the router selects them.

## Compilation

Generation in tok/sec.

| Mode | Nemotron 3 Nano 4B (FP8) | Nemotron 3 Nano 30B | Nemotron 3.5 Lightning 30B | Nemotron 3.5 Bolt 74B | Nemotron 3.5 Super VL 120B | Nemotron 3 Super 120B |
|---|---|---|---|---|---|---|
| Eager | 25.19 | 39.66 | 41.47 | 21.66 | 2.42 | 1.84 |
| `--compile` | n/a | 39.19 | 41.22 | n/a | 2.37 | 1.78 |
| `--compile-model` | 25.16 | 39.56 | 42.02 | 21.58 | n/a | n/a |

## Other hardware

Nemotron 3.5 Bolt, one request at a time:

| Hardware | Software | Generation | Source |
|---|---|---|---|
| RTX Spark (Surface Laptop Ultra, 128 GB) | llama.cpp with the LiLiCorr drafter | 83.99 tok/sec | [NVIDIA technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-Technical-Report.pdf), Table 8 |
| Apple M4 Max, 128 GB | oMLX | 59 to 60 tok/sec | [txgsync model card](https://huggingface.co/txgsync/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-MLX) |
| Apple M3 Pro, 36 GiB | this adapter | 21.66 tok/sec | above |

Nemotron 3.5 Super VL on GPUs, serving concurrent requests with vLLM at 50
tok/sec or more per user, from NVIDIA's
[technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf):

| Hardware | Weights | Output throughput |
|---|---|---|
| H100 80GB | BF16 | 522 tok/sec per GPU |
| H100 80GB | NVFP4 | 970 tok/sec per GPU |
| GB200 | BF16 | 1,778 tok/sec per GPU |
| GB200 | NVFP4 | 4,324 tok/sec per GPU |

## Reproduce

```sh
make run               MODEL_DIR=<checkpoint>   # eager
make run-compile       MODEL_DIR=<checkpoint>   # --compile
make run-compile-model MODEL_DIR=<checkpoint>   # --compile-model
make gsm8k             MODEL_DIR=<checkpoint>
```
