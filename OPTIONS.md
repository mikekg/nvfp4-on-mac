# nvfp4-stream options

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
| `--no-think` | Ask the chat template for an answer without thinking |
| `--trust-remote-code` | Allow Hugging Face remote code while loading |
| `--check-only` | Validate and summarize the checkpoint without loading the model |
| `--mlx-cache-gib GIB` | MLX cache limit; default `0.5` GiB |
| `--compile` | Compile NVFP4 expert compute with MLX |
| `--compile-model` | Compile the complete decode step with MLX |
| `--round-activations` | Round activations to NVFP4 before each NVFP4 matmul |
| `--no-fp8-kernels` | Expand FP8 weights to BF16 while loading |
| `--runs N` | Sequential runs sharing one loaded model and expert cache; default `1` |
