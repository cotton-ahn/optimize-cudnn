# Engine replay comparison

unet · 96×96 · batch 32 · fp16 · NVIDIA GeForce RTX 2080 Ti · cuda:0
PyTorch 2.14.1+cu126 · CUDA 12.6 · cuDNN 9.10.2.21 · driver 580.196.07

Training includes loading, transfers and any first-use search or plan construction inside the epochs. It excludes process startup, offline tuning, external setup, evaluation and profiling.

Each summary uses medians across the paired seeds. Total is the median of complete three-epoch runs. Later is the median of each run’s mean for epochs 2 and 3. Speedup divides baseline time by the corresponding measured time.

| Method | Epoch 1 (s) | Later (s) | Later speedup | Total (s) | Speedup | mean_iou |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 4.396 | 3.480 | 1.000× | 11.355 | 1.000× | 0.72225 |
| replay | 4.748 | 3.375 | 1.031× | 11.498 | 0.988× | 0.71625 |

Test changes use percentage points against each seed’s baseline. Lower perplexity and higher accuracy or mean IoU indicate better results.

| Seed | Method | Epochs (s) | Total (s) | Speedup | Test | Test change |
|---:|---|---|---:|---:|---:|---:|
| 1729 | baseline | 4.424 / 3.514 / 3.502 | 11.441 | 1.000× | 0.73426 | +0.000 |
| 1729 | replay | 4.719 / 3.315 / 3.270 | 11.303 | 1.012× | 0.72604 | -0.822 |
| 1730 | baseline | 4.367 / 3.451 / 3.453 | 11.270 | 1.000× | 0.71025 | +0.000 |
| 1730 | replay | 4.778 / 3.460 / 3.454 | 11.692 | 0.964× | 0.70645 | -0.379 |

## Replay evidence

Executions count the entire replay session, including evaluation and profiling when enabled. Profiler matches count distinct graph configurations observed in the separate profiling step.

| Seed | Matched graphs | Profiler matches | Executions | Failures | Callback errors |
|---:|---:|---:|---:|---:|---:|
| 1729 | 22 | 22 | 10368 | 0 | 0 |
| 1730 | 22 | 22 | 10368 | 0 | 0 |
