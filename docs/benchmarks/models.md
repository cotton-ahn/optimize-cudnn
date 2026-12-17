# Training benchmark

Records · ok 26

Epochs include input transfer and first-use search. Each epoch column shows the median across seeds. Total is the median of complete training times. The test metric is the mean across seeds.

Promotion requires three epochs, at least 2 matched seeds and 1.05× speedup. Each seed must stay within the quality tolerance of 1 percentage point for accuracy or mIoU, or 1% for perplexity, and must finish no slower than default.

## mobilenet_v3_small · 32×32 · batch 128 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · accuracy (higher is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 18.07 / 16.08 / 16.05 | 50.20 | 0.2724 | 0.14 | 1.000 | baseline |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | cudnn-benchmark | 2 | 34.28 / 15.74 / 15.61 | 65.63 | 0.2678 | 0.20 | 0.765 | insufficient_speedup, slower_on_paired_seed |

Largest differences in correlated GPU time from separate profiler steps

- `features.3.block.0.0` backward · 9.10.2.21 default 188.8 µs → 9.10.2.21 cudnn-benchmark 51.1 µs (2 matched seeds)
- `features.4.block.0.0` backward · 9.10.2.21 default 185.7 µs → 9.10.2.21 cudnn-benchmark 48.5 µs (2 matched seeds)
- `features.11.block.3.0` forward · 9.10.2.21 default 78.8 µs → 9.10.2.21 cudnn-benchmark 33.8 µs (2 matched seeds)

## resnet18 · 32×32 · batch 128 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · accuracy (higher is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 10.80 / 10.55 / 10.30 | 31.64 | 0.4500 | 0.60 | 1.000 | baseline |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | cudnn-benchmark | 2 | 27.46 / 10.25 / 10.38 | 48.08 | 0.4559 | 0.96 | 0.658 | insufficient_speedup, slower_on_paired_seed |

Largest differences in correlated GPU time from separate profiler steps

- `layer4.1.conv2` backward · 9.10.2.21 default 657.6 µs → 9.10.2.21 cudnn-benchmark 515.4 µs (2 matched seeds)
- `layer4.0.conv2` backward · 9.10.2.21 default 656.2 µs → 9.10.2.21 cudnn-benchmark 515.6 µs (2 matched seeds)
- `layer4.1.conv1` backward · 9.10.2.21 default 668.6 µs → 9.10.2.21 cudnn-benchmark 528.0 µs (2 matched seeds)

## vit_tiny · 64×64 · batch 128 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · accuracy (higher is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | sdpa-efficient | 2 | 11.99 / 11.63 / 11.63 | 35.26 | 0.2366 | 0.43 | 1.023 | insufficient_speedup |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 13.12 / 11.27 / 11.68 | 36.07 | 0.2366 | 0.43 | 1.000 | baseline |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | sdpa-math | 2 | 14.10 / 13.30 / 14.18 | 41.59 | 0.2378 | 0.51 | 0.867 | insufficient_speedup, slower_on_paired_seed |
| 12.6 | 9.29.0.40 | 2.14.1+cu126 | default | 2 | 12.03 / 11.72 / 11.69 | 35.44 | 0.2379 | 0.43 | 1.000 | baseline |

Largest differences in correlated GPU time from separate profiler steps

- `encoder.layers.0.self_attn` forward · 9.10.2.21 sdpa-math 624.4 µs → 9.10.2.21 default 295.2 µs (2 matched seeds)
- `encoder.layers.2.self_attn` forward · 9.10.2.21 sdpa-math 624.7 µs → 9.10.2.21 default 295.7 µs (2 matched seeds)
- `encoder.layers.1.self_attn` forward · 9.10.2.21 sdpa-math 624.7 µs → 9.10.2.21 default 295.7 µs (2 matched seeds)

## unet · 96×96 · batch 32 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · mean_iou (higher is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 7.13 / 3.38 / 3.39 | 13.90 | 0.7223 | 0.90 | 1.000 | baseline |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | cudnn-benchmark | 2 | 22.02 / 3.24 / 3.31 | 28.57 | 0.7293 | 1.17 | 0.486 | insufficient_speedup, slower_on_paired_seed |

Largest differences in correlated GPU time from separate profiler steps

- `decoders.2.3` backward · 9.10.2.21 default 1424.2 µs → 9.10.2.21 cudnn-benchmark 836.0 µs (1 matched seed)
- `encoders.0.3` backward · 9.10.2.21 default 1416.1 µs → 9.10.2.21 cudnn-benchmark 833.9 µs (1 matched seed)
- `decoders.0.0` forward · 9.10.2.21 default 459.5 µs → 9.10.2.21 cudnn-benchmark 333.1 µs (1 matched seed)

## gpt_small · 64 · batch 32 · fp16

NVIDIA GeForce RTX 2080 Ti · driver 580.196.07 · full splits · perplexity (lower is better)

| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | sdpa-efficient | 2 | 23.03 / 22.69 / 22.08 | 67.80 | 44.5203 | 0.27 | 1.026 | insufficient_speedup, slower_on_paired_seed |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | default | 2 | 23.18 / 23.16 / 23.22 | 69.56 | 44.5203 | 0.27 | 1.000 | baseline |
| 12.6 | 9.10.2.21 | 2.14.1+cu126 | sdpa-math | 2 | 29.53 / 29.37 / 27.97 | 86.88 | 44.5206 | 0.30 | 0.801 | insufficient_speedup, slower_on_paired_seed |

Largest differences in correlated GPU time from separate profiler steps

- `blocks.0` forward · 9.10.2.21 sdpa-math 173.1 µs → 9.10.2.21 sdpa-efficient 38.7 µs (2 matched seeds)
- `blocks.3` forward · 9.10.2.21 sdpa-math 172.4 µs → 9.10.2.21 sdpa-efficient 39.1 µs (2 matched seeds)
- `blocks.1` forward · 9.10.2.21 sdpa-math 172.0 µs → 9.10.2.21 sdpa-efficient 39.0 µs (2 matched seeds)
