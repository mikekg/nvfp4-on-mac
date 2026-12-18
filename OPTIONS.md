# Options

## nvfp4-stream

| Flag | Does |
|---|---|
| `-h`, `--help` | Show this help message and exit |
| `--model DIR` | Local Hugging Face checkpoint directory |
| `--max-tokens N` | Most tokens to generate per answer (default: 4096) |
| `--think`, `--no-think` | `--no-think` asks the chat template for an answer without thinking |
| `--chat-template-args JSON` | Other arguments for the chat template, as a JSON object (see OPTIONS.md) |
| `--prefill-chunk N` | Prompt tokens processed at once (default: 2048 with all experts in memory, else what one layer's expert cache holds) |
| `--expert-mode {auto,resident,stream}` | Resident holds every routed expert in memory, stream reads experts from the checkpoint as the router selects them (default: auto, resident when the checkpoint fits in memory) |
| `--expert-budget-gib GIB` | Memory for the expert cache in stream mode (default: 8) |
| `--workers N` | Threads that read experts (default: 6) |
| `--device {metal,cpu}` | MLX device (default: metal) |
| `--mlx-cache-gib GIB` | Limit of MLX's buffer cache (default: 0.5) |
| `--round-activations` | Round activations to NVFP4 before each NVFP4 matmul |
| `--fp8-kernels`, `--no-fp8-kernels` | `--no-fp8-kernels` expands FP8 weights to BF16 while loading |
| `--compile` | Compile NVFP4 expert compute with MLX |
| `--compile-model` | Compile the whole one-token decode step (Nemotron-H checkpoints that fit in memory) |
| `--stats-output FILE` | Write run metrics as JSON |
| `--verbose`, `--no-verbose` | Print the run summary and per-run statistics as JSON |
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
| `--model-file FILE` | Nemotron 3.5 Bolt: path to txgsync's `nemotron_bolt.py`; default: the file `nvfp4_stream/model_files.json` names for the model |
| `--check-only` | Validate and summarize the checkpoint without loading the model |
| `--mlx-cache-gib GIB` | MLX cache limit; default `0.5` GiB |
| `--compile` | Compile NVFP4 expert compute with MLX |
| `--compile-model` | Compile the whole one-token decode step (Nemotron-H checkpoints that fit in memory) |
| `--runs N` | Generate this many times in one process (default: 1) |

## nvfp4-eval

| Flag | Does |
|---|---|
| `-h`, `--help` | Show this help message and exit |
| `--model DIR` | Local Hugging Face checkpoint directory |
| `--max-tokens N` | Most tokens to generate per answer (default: 4096) |
| `--think`, `--no-think` | `--no-think` asks the chat template for an answer without thinking |
| `--chat-template-args JSON` | Other arguments for the chat template, as a JSON object (see OPTIONS.md) |
| `--prefill-chunk N` | Prompt tokens processed at once (default: 512 with all experts in memory, else what one layer's expert cache holds) |
| `--expert-mode {auto,resident,stream}` | Resident holds every routed expert in memory, stream reads experts from the checkpoint as the router selects them (default: auto, resident when the checkpoint fits in memory) |
| `--expert-budget-gib GIB` | Memory for the expert cache in stream mode (default: 8) |
| `--workers N` | Threads that read experts (default: 6) |
| `--device {metal,cpu}` | MLX device (default: metal) |
| `--mlx-cache-gib GIB` | Limit of MLX's buffer cache (default: 0.5) |
| `--round-activations` | Round activations to NVFP4 before each NVFP4 matmul |
| `--fp8-kernels`, `--no-fp8-kernels` | `--no-fp8-kernels` expands FP8 weights to BF16 while loading |
| `--compile` | Compile NVFP4 expert compute with MLX |
| `--compile-model` | Compile the whole one-token decode step (Nemotron-H checkpoints that fit in memory) |
| `--stats-output FILE` | Write run metrics as JSON |
| `--verbose`, `--no-verbose` | Print the run summary and per-run statistics as JSON |
| `--speed` | Print prompt and generation tok/sec on one line after the text |
| `--expert-stats` | Report per-run expert-cache statistics |
| `--trust-remote-code` | Let the tokenizer run code from the checkpoint |
| `--limit N` | Score only the first N questions |
| `--output-dir DIR` | Directory for the scores, the answers and the resume file |

## Chat template arguments

`--chat-template-args` takes a JSON object, for example
`--chat-template-args '{"medium_effort": true}'`. The Nemotron chat templates
read these keys:

| Key | Values | Does | Models |
|---|---|---|---|
| `enable_thinking` | `true` (default), `false` | `false` asks for an answer without thinking; the same as `--no-think` | All Nemotron models |
| `medium_effort` | `true`, `false` (default) | `true` asks for medium reasoning effort | Nemotron 3.5 Super VL, Nemotron 3.5 Bolt |
| `truncate_history_thinking` | `true` (default), `false` | `false` keeps the thinking of earlier assistant turns in the prompt | All Nemotron models |
