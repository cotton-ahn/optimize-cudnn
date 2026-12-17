# Training benchmark

Records · ok 6

Epochs include input transfer and first-use search. Each epoch column shows the median across seeds. Total is the median of complete training times. The test metric is the mean across seeds.

Promotion requires three epochs, at least 2 matched seeds and 1.05× speedup. Each seed must stay within the quality tolerance of 1 percentage point for accuracy or mIoU, or 1% for perplexity, and must finish no slower than default.

## unet · 160×160 · batch 32 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · mean_iou (higher is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 8.75 / 7.73 / 7.73 | 24.20 | 0.7231 | 2.45 | 1.000 | baseline |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | heuristic-b | 2 | 8.74 / 7.76 / 7.78 | 24.28 | 0.7231 | 2.45 | 0.997 | insufficient_speedup, slower_on_paired_seed, unchanged_execution_plans |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | channels-last | 2 | 8.94 / 7.93 / 7.95 | 24.82 | 0.7281 | 2.45 | 0.975 | insufficient_speedup, slower_on_paired_seed |

Observed 46 distinct cuDNN graphs. 0 used multiple engine configurations.

Largest differences in correlated GPU time from separate profiler steps

- `decoders.2.0` backward · 9.10.2.21 channels-last 4137.4 µs → 9.10.2.21 default 4093.2 µs (2 matched seeds)
- `decoders.1.3` backward · 9.10.2.21 heuristic-b 1302.0 µs → 9.10.2.21 default 1265.2 µs (2 matched seeds)
- `encoders.0.3` backward · 9.10.2.21 heuristic-b 2434.8 µs → 9.10.2.21 default 2409.3 µs (2 matched seeds)
