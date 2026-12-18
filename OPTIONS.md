# nvfp4-stream options

| Flag | Does |
|---|---|
| `-h`, `--help` | Show this help message and exit |
| `--model DIR` | Local Hugging Face checkpoint directory |
| `--prompt TEXT` | One user message (default: Hello) |
| `--output FILE` | Write generated text to this file |
| `--stats-output FILE` | Write run metrics as JSON |
| `--verbose`, `--no-verbose` | Print the run summary and per-run statistics as JSON |
| `--speed` | Print prompt and generation tok/sec on one line after the text |
| `--quiet-inference` | Suppress generated text |
| `--expert-stats` | Report per-run expert-cache statistics |
| `--max-tokens N` | Tokens to generate (default: 1) |
| `--prefill-chunk N` | Prompt tokens processed at once (default: 2048 with all experts in memory, else what one layer's expert cache holds) |
| `--expert-budget-gib GIB` | Memory for the expert cache in stream mode (default: 8) |
| `--expert-mode {auto,resident,stream}` | Resident holds every routed expert in memory, stream reads experts from the checkpoint as the router selects them (default: auto, resident when the checkpoint fits in memory) |
| `--workers N` | Threads that read experts (default: 6) |
| `--device {metal,cpu}` | MLX device (default: metal) |
| `--temp FLOAT` | Sampling temperature (default: 0, greedy) |
| `--top-p FLOAT` | Nucleus sampling threshold (default: 1) |
| `--raw-prompt` | Skip the chat template |
| `--think`, `--no-think` | `--no-think` asks the chat template for an answer without thinking |
| `--trust-remote-code` | Let the tokenizer run code from the checkpoint |
| `--check-only` | Print the checkpoint summary and exit without loading |
| `--mlx-cache-gib GIB` | Limit of MLX's buffer cache (default: 0.5) |
| `--compile` | Compile NVFP4 expert compute with MLX |
| `--compile-model` | Compile the whole one-token decode step (Nemotron-H checkpoints that fit in memory) |
| `--round-activations` | Round activations to NVFP4 before each NVFP4 matmul |
| `--fp8-kernels`, `--no-fp8-kernels` | `--no-fp8-kernels` expands FP8 weights to BF16 while loading |
| `--runs N` | Generate this many times in one process (default: 1) |
