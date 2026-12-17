# Engine replay comparison

mobilenet_v3_small · 32×32 · batch 128 · fp16 · NVIDIA GeForce RTX 2080 Ti · cuda:0
PyTorch 2.14.1+cu126 · CUDA 12.6 · cuDNN 9.29.0.40 · driver 580.196.07

Training includes loading, transfers and any first-use search or plan construction inside the epochs. It excludes process startup, offline tuning, external setup, evaluation and profiling.

Each summary uses medians across the paired seeds. Total is the median of complete three-epoch runs. Later is the median of each run’s mean for epochs 2 and 3. Speedup divides baseline time by the corresponding measured time.

| Method | Epoch 1 (s) | Later (s) | Later speedup | Total (s) | Speedup | accuracy |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 15.925 | 16.667 | 1.000× | 49.258 | 1.000× | 0.26835 |
| replay | 15.136 | 10.046 | 1.659× | 35.227 | 1.398× | 0.26220 |

Test changes use percentage points against each seed’s baseline. Lower perplexity and higher accuracy or mean IoU indicate better results.

| Seed | Method | Epochs (s) | Total (s) | Speedup | Test | Test change |
|---:|---|---|---:|---:|---:|---:|
| 1729 | baseline | 14.463 / 15.996 / 13.819 | 44.277 | 1.000× | 0.26380 | +0.000 |
| 1729 | replay | 13.285 / 7.916 / 9.374 | 30.575 | 1.448× | 0.25380 | -1.000 |
| 1730 | baseline | 17.387 / 18.190 / 18.663 | 54.239 | 1.000× | 0.27290 | +0.000 |
| 1730 | replay | 16.987 / 13.515 / 9.378 | 39.880 | 1.360× | 0.27060 | -0.230 |

## Replay evidence

Executions count the entire replay session, including evaluation and profiling when enabled. Profiler matches count distinct graph configurations observed in the separate profiling step.

| Seed | Matched graphs | Profiler matches | Executions | Failures | Callback errors |
|---:|---:|---:|---:|---:|---:|
| 1729 | 73 | 73 | 115146 | 0 | 0 |
| 1730 | 73 | 73 | 115146 | 0 | 0 |
