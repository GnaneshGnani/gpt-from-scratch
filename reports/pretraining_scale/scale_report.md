# GPT Scale Report

All runs used the same packed FineWeb-Edu BPE16k token stream, context length 1024, 8 GPUs, and 98.3M training tokens.

| run | params | layers | embd | val loss | ppl | tokens/sec | gpu hours | max reserved GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiny | 11.6M | 4 | 256 | 5.2614 | 192.76 | 667279 | 0.327 | 1.98 |
| small | 42.1M | 8 | 512 | 4.7072 | 110.74 | 169854 | 1.286 | 2.94 |
| medium | 110.4M | 12 | 768 | 4.3553 | 77.89 | 61943 | 3.527 | 5.66 |

## Read

- Validation loss improves monotonically with model size at the fixed token budget.
- Throughput drops as model size increases, which gives the expected quality/compute tradeoff.
- Loss-vs-log-parameter slope from tiny to medium: `-0.4023`.

## Plots

- `loss_vs_params.png`
- `throughput_vs_params.png`
