# Engine replay comparison

unet · 96×96 · batch 32 · fp16 · NVIDIA GeForce RTX 2080 Ti · cuda:0
PyTorch 2.14.1+cu126 · CUDA 12.6 · cuDNN 9.29.0.40 · driver 580.196.07

Training includes loading, transfers and any first-use search or plan construction inside the epochs. It excludes process startup, offline tuning, external setup, evaluation and profiling.

Each summary uses medians across the paired seeds. Total is the median of complete three-epoch runs. Later is the median of each run’s mean for epochs 2 and 3. Speedup divides baseline time by the corresponding measured time.

| Method | Epoch 1 (s) | Later (s) | Later speedup | Total (s) | Speedup | mean_iou |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 3.918 | 3.298 | 1.000× | 10.513 | 1.000× | 0.71749 |
| replay | 4.234 | 3.299 | 1.000× | 10.832 | 0.971× | 0.72952 |

Test changes use percentage points against each seed’s baseline. Lower perplexity and higher accuracy or mean IoU indicate better results.

| Seed | Method | Epochs (s) | Total (s) | Speedup | Test | Test change |
|---:|---|---|---:|---:|---:|---:|
| 1729 | baseline | 4.033 / 3.403 / 3.297 | 10.732 | 1.000× | 0.72759 | +0.000 |
| 1729 | replay | 4.132 / 3.220 / 3.218 | 10.569 | 1.015× | 0.73510 | +0.752 |
| 1730 | baseline | 3.803 / 3.174 / 3.317 | 10.293 | 1.000× | 0.70739 | +0.000 |
| 1730 | replay | 4.337 / 3.361 / 3.396 | 11.094 | 0.928× | 0.72393 | +1.654 |

## Replay evidence

Executions count the entire replay session, including evaluation and profiling when enabled. Profiler matches count distinct graph configurations observed in the separate profiling step.

| Seed | Matched graphs | Profiler matches | Executions | Failures | Callback errors |
|---:|---:|---:|---:|---:|---:|
| 1729 | 21 | 21 | 10026 | 0 | 0 |
| 1730 | 21 | 21 | 10026 | 0 | 0 |
