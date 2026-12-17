# Engine replay comparison

mobilenet_v3_small · 32×32 · batch 128 · fp16 · NVIDIA GeForce RTX 2080 Ti · cuda:0
PyTorch 2.14.1+cu126 · CUDA 12.6 · cuDNN 9.10.2.21 · driver 580.196.07

Training includes loading, transfers and any first-use search or plan construction inside the epochs. It excludes process startup, offline tuning, external setup, evaluation and profiling.

Each summary uses medians across the paired seeds. Total is the median of complete three-epoch runs. Later is the median of each run’s mean for epochs 2 and 3. Speedup divides baseline time by the corresponding measured time.

| Method | Epoch 1 (s) | Later (s) | Later speedup | Total (s) | Speedup | accuracy |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 15.615 | 14.414 | 1.000× | 44.443 | 1.000× | 0.27240 |
| search | 35.222 | 15.977 | 0.902× | 67.176 | 0.662× | 0.26835 |
| replay | 15.613 | 15.532 | 0.928× | 46.678 | 0.952× | 0.27080 |

Test changes use percentage points against each seed’s baseline. Lower perplexity and higher accuracy or mean IoU indicate better results.

| Seed | Method | Epochs (s) | Total (s) | Speedup | Test | Test change |
|---:|---|---|---:|---:|---:|---:|
| 1729 | baseline | 13.298 / 14.140 / 12.286 | 39.724 | 1.000× | 0.27110 | +0.000 |
| 1729 | search | 34.895 / 15.738 / 15.781 | 66.414 | 0.598× | 0.25630 | -1.480 |
| 1729 | replay | 16.493 / 15.573 / 15.823 | 47.889 | 0.830× | 0.26550 | -0.560 |
| 1730 | baseline | 17.931 / 15.238 / 15.992 | 49.161 | 1.000× | 0.27370 | +0.000 |
| 1730 | search | 35.549 / 16.104 / 16.285 | 67.939 | 0.724× | 0.28040 | +0.670 |
| 1730 | replay | 14.734 / 14.202 / 16.531 | 45.467 | 1.081× | 0.27610 | +0.240 |

## Replay evidence

Executions count the entire replay session, including evaluation and profiling when enabled. Profiler matches count distinct graph configurations observed in the separate profiling step.

| Seed | Matched graphs | Profiler matches | Executions | Failures | Callback errors |
|---:|---:|---:|---:|---:|---:|
| 1729 | 64 | 64 | 99064 | 0 | 0 |
| 1730 | 64 | 64 | 99064 | 0 | 0 |
