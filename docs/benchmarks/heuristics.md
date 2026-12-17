# Training benchmark

Records · ok 24

Epochs include input transfer and first-use search. Each epoch column shows the median across seeds. Total is the median of complete training times. The test metric is the mean across seeds.

Promotion requires three epochs, at least 2 matched seeds and 1.05× speedup. Each seed must stay within the quality tolerance of 1 percentage point for accuracy or mIoU, or 1% for perplexity, and must finish no slower than default.

## unet · 96×96 · batch 16 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · mean_iou (higher is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | heuristic-a | 2 | 6.38 / 5.19 / 4.53 | 16.09 | 0.7535 | 0.49 | 1.072 | unchanged_execution_plans |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | heuristic-b | 2 | 6.13 / 5.35 / 4.72 | 16.19 | 0.7535 | 0.49 | 1.065 | unchanged_execution_plans |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 6.69 / 5.78 / 4.79 | 17.25 | 0.7535 | 0.49 | 1.000 | baseline |
| 12.6 | 9.29.0.40 | 2.14.1+cu126 | heuristic-a | 2 | 5.74 / 5.11 / 5.18 | 16.03 | 0.7553 | 0.49 | 1.028 | insufficient_speedup, slower_on_paired_seed, unchanged_execution_plans |
| 12.6 | 9.29.0.40 | 2.14.1+cu126 | default | 2 | 5.67 / 5.28 / 5.52 | 16.48 | 0.7553 | 0.49 | 1.000 | baseline |
| 12.6 | 9.29.0.40 | 2.14.1+cu126 | heuristic-b | 2 | 5.88 / 5.37 / 5.33 | 16.58 | 0.7553 | 0.49 | 0.994 | insufficient_speedup, slower_on_paired_seed, unchanged_execution_plans |

Observed 44 distinct cuDNN graphs. 31 used multiple engine configurations.

Largest differences in correlated GPU time from separate profiler steps

- `head` backward · 9.29.0.40 heuristic-a 429.8 µs → 9.10.2.21 heuristic-b 187.7 µs (2 matched seeds)
- `encoders.0.3` backward · 9.10.2.21 heuristic-a 717.9 µs → 9.29.0.40 default 490.1 µs (2 matched seeds)
- `decoders.2.3` backward · 9.10.2.21 default 715.3 µs → 9.29.0.40 default 490.6 µs (2 matched seeds)

## unet · 96×96 · batch 32 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · mean_iou (higher is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | heuristic-b | 2 | 4.33 / 3.32 / 3.36 | 11.01 | 0.7223 | 0.90 | 1.024 | insufficient_speedup, unchanged_execution_plans |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | heuristic-a | 2 | 4.27 / 3.41 / 3.37 | 11.05 | 0.7223 | 0.90 | 1.021 | insufficient_speedup, slower_on_paired_seed, unchanged_execution_plans |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 4.37 / 3.47 / 3.44 | 11.28 | 0.7223 | 0.90 | 1.000 | baseline |
| 12.6 | 9.29.0.40 | 2.14.1+cu126 | heuristic-b | 2 | 4.03 / 3.37 / 3.45 | 10.85 | 0.7175 | 0.90 | 1.009 | insufficient_speedup, slower_on_paired_seed, unchanged_execution_plans |
| 12.6 | 9.29.0.40 | 2.14.1+cu126 | default | 2 | 4.11 / 3.38 / 3.46 | 10.95 | 0.7175 | 0.90 | 1.000 | baseline |
| 12.6 | 9.29.0.40 | 2.14.1+cu126 | heuristic-a | 2 | 4.10 / 3.54 / 3.51 | 11.15 | 0.7175 | 0.90 | 0.982 | insufficient_speedup, slower_on_paired_seed, unchanged_execution_plans |

Observed 44 distinct cuDNN graphs. 28 used multiple engine configurations.

Largest differences in correlated GPU time from separate profiler steps

- `encoders.0.3` backward · 9.10.2.21 default 1432.5 µs → 9.29.0.40 heuristic-a 992.0 µs (2 matched seeds)
- `decoders.2.3` backward · 9.10.2.21 heuristic-b 1425.4 µs → 9.29.0.40 heuristic-b 987.9 µs (2 matched seeds)
- `head` backward · 9.29.0.40 heuristic-a 527.5 µs → 9.10.2.21 heuristic-b 361.5 µs (2 matched seeds)
