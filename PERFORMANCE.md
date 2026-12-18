# Performance

Apple M3 Pro, 36 GiB unified memory. One request, 500 generated tokens.

| Model | Parameters | Size | Generation, tok/sec | Prompt, tok/sec | Peak memory | Read from SSD per token | Expert cache hits | GSM8K, strict / flexible |
|---|---|---|---|---|---|---|---|---|
| Nemotron 3 Nano 4B (FP8) | 3.97 B | 5.27 GB | 25.19 | 199.98 | 5.66 GB | 0 GB | n/a | n/a |
| Nemotron 3 Nano 30B | 31.58 B | 19.34 GB | 39.66 | 95.74 | 20.07 GB | 0 GB | n/a | 90.45% / 90.45% |
| Nemotron 3.5 Lightning 30B | 31.58 B | 18.89 GB | 41.47 | 106.51 | 19.64 GB | 0 GB | n/a | 83.32% / 86.50% |
| Nemotron 3.5 Bolt 74B | 74.04 B | 22.39 GB | 21.66 | 48.37 | 23.22 GB | 0 GB | n/a | 91.43% / 92.42% |
| Nemotron 3.5 Super VL 120B | 120.67 B | 71.53 GB | 2.42 | 2.59 | 17.35 GB | 1.09 GB | 60.1% | n/a |
| Nemotron 3 Super 120B | 120.67 B | 74.41 GB | 1.84 | 2.49 | 24.88 GB | 1.30 GB | 52.4% | n/a |

The two 120B models hold 69 of the 512 experts of each layer in an 8 GiB
cache and read the others from the SSD as the router selects them.

Nemotron 3.5 Bolt on other machines:

| Machine | Generation, tok/sec | Source |
|---|---|---|
| RTX Spark (Surface Laptop Ultra, 128 GB) | 83.99 | [NVIDIA technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-Technical-Report.pdf) |
| Apple M4 Max, 128 GB | 59 to 60 | [txgsync model card](https://huggingface.co/txgsync/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-MLX) |
