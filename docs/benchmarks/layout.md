# Training benchmark

Records · ok 8

Epochs include input transfer and first-use search. Each epoch column shows the median across seeds. Total is the median of complete training times. The test metric is the mean across seeds.

Promotion requires three epochs, at least 2 matched seeds and 1.05× speedup. Each seed must stay within the quality tolerance of 1 percentage point for accuracy or mIoU, or 1% for perplexity, and must finish no slower than default.

## resnet18 · 32×32 · batch 128 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · accuracy (higher is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | channels-last | 2 | 10.74 / 10.19 / 10.23 | 31.16 | 0.4379 | 0.53 | 1.021 | insufficient_speedup, quality_regression |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 10.97 / 10.44 / 10.42 | 31.83 | 0.4500 | 0.60 | 1.000 | baseline |

Observed 64 distinct cuDNN graphs. 0 used multiple engine configurations.

Largest differences in correlated GPU time from separate profiler steps

- `fc` forward · 9.10.2.21 channels-last 8.3 µs → 9.10.2.21 default 8.1 µs (2 matched seeds)
- `fc` backward · 9.10.2.21 default 19.9 µs → 9.10.2.21 channels-last 19.8 µs (2 matched seeds)

## unet · 96×96 · batch 32 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · mean_iou (higher is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | channels-last | 2 | 4.39 / 3.39 / 3.49 | 11.26 | 0.7212 | 0.90 | 1.003 | insufficient_speedup, slower_on_paired_seed |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 4.39 / 3.45 / 3.46 | 11.29 | 0.7223 | 0.90 | 1.000 | baseline |

Observed 46 distinct cuDNN graphs. 0 used multiple engine configurations.

Largest differences in correlated GPU time from separate profiler steps

- `decoders.2.0` backward · 9.10.2.21 channels-last 1451.6 µs → 9.10.2.21 default 1446.4 µs (1 matched seed)
- `encoders.0.3` backward · 9.10.2.21 default 1431.5 µs → 9.10.2.21 channels-last 1427.0 µs (1 matched seed)
- `encoders.2.3` backward · 9.10.2.21 channels-last 415.9 µs → 9.10.2.21 default 411.9 µs (1 matched seed)
