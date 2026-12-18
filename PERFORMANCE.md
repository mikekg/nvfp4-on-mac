# Performance

Apple M3 Pro, 36 GiB unified memory. One request, 500 generated tokens.

| Model | Parameters | Size | Generation, tok/sec | Prompt, tok/sec | Peak memory | Read from SSD per token | Expert cache hits | GSM8K, strict / flexible |
|---|---|---|---|---|---|---|---|---|
| Nemotron 3 Nano 4B (FP8) | 3.97 B | 5.27 GB | 25.19 | 199.98 | 5.66 GB | 0 GB | n/a | n/a |
| Nemotron 3 Nano 30B | 31.58 B | 19.34 GB | 39.66 | 95.74 | 20.07 GB | 0 GB | n/a | 90.45% / 90.45% |
| Nemotron 3.5 Lightning 30B | 31.58 B | 18.89 GB | 41.47 | 106.51 | 19.64 GB | 0 GB | n/a | 83.32% / 86.50% |
| Nemotron 3.5 Bolt 74B | 74.04 B | 22.39 GB | 21.66 | 48.37 | 23.22 GB | 0 GB | n/a | 91.43% / 92.42% |
| Nemotron 3.5 Super VL 120B | 120.67 B | 71.53 GB | 2.42 | 2.59 | 17.35 GB | 1.09 GB | 60.1% | n/a |

Nemotron 3.5 Super VL 120B runs with its experts streamed from the SSD. Its 40
MoE layers hold 63.4 GB of routed experts: 512 per layer, 3.1 MB each, of which
a token uses 22 per layer. The expert cache (`--expert-budget-gib`, 8 GiB) is
divided evenly among the layers, which gives each layer room for 69 experts,
and evicts the least recently used expert when a layer is full. Of the 880
experts a token selects, 60.1% were in the cache; the other 351 were read from
the SSD, 1.09 GB per token.
