# Training benchmark

Records · ok 4

Epochs include input transfer and first-use search. Each epoch column shows the median across seeds. Total is the median of complete training times. The test metric is the mean across seeds.

Promotion requires three epochs, at least 2 matched seeds and 1.05× speedup. Each seed must stay within the quality tolerance of 1 percentage point for accuracy or mIoU, or 1% for perplexity, and must finish no slower than default.

## unet · 96×96 · batch 32 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · mean_iou (higher is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 4.34 / 3.36 / 3.38 | 11.09 | 0.7223 | 0.90 | 1.000 | baseline |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | heuristic-fallback | 2 | 10.25 / 9.95 / 10.00 | 30.20 | 0.7220 | 0.86 | 0.367 | insufficient_speedup, slower_on_paired_seed |

Observed 44 distinct cuDNN graphs. 44 used multiple engine configurations.

Largest differences in correlated GPU time from separate profiler steps

- `decoders.2.0` backward · 9.10.2.21 heuristic-fallback 7888.9 µs → 9.10.2.21 default 1443.5 µs (2 matched seeds)
- `decoders.2.0` forward · 9.10.2.21 heuristic-fallback 5481.3 µs → 9.10.2.21 default 698.2 µs (2 matched seeds)
- `decoders.1.0` backward · 9.10.2.21 heuristic-fallback 5324.3 µs → 9.10.2.21 default 791.0 µs (2 matched seeds)
