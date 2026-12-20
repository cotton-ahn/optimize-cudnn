# RTX 2080 Ti training measurements

[46개 cuDNN 버전과 연산 조건 402개, 입력 크기별 실험과 새 모델 추천 검증](scale/README.md)

[46개 cuDNN 빌드의 추천 목록, 검색용 DB와 3에폭 실험 결과](history/README.md)

This page describes the original whole-workload policy experiments. For the separate 0.3.0 implementation and actual engine substitutions in PyTorch training, see [per-operation replay measurements](replay/README.md).

Run date 2026-12-17. Two 11 GiB RTX 2080 Ti cards, SM 7.5, Linux driver 580.196.07, Python 3.12, PyTorch 2.14.1+cu126, torchvision 0.29.1+cu126 and CUDA 12.6. All 68 full training trials used FP16 autocast, AdamW, two loader workers, three epochs per trial, a held-out test split and a subsequent profiler step. Each configuration used seeds 1729 and 1730. Peak PyTorch reserved memory was 2.45 GiB with an 85% allocator cap. Machine-readable [per-trial results](trials.json) include epoch wall time, CUDA step intervals, quality, VRAM, leading kernel names and engine IDs where captured.

**The original policy comparisons below kept the default.** These results are specific to these builds, inputs and short training budget. They do not establish a general ranking of cuDNN releases.

The [whole-model tree experiment](tree/README.md) found two U-Net input-gradient replacements that passed all four independent three-epoch comparisons on cuDNN 9.29.0.40. The combined time reduction was 0.85% with unchanged test mIoU.

The [multi-start experiment](forest/README.md) measured 3,790 single and paired substitutions and 1,061 beam decisions. None of the three new combinations tested in full training passed every speed and quality check.

| Experiment | Full trials | What was compared |
|---|---|---|
| [Five model families](models.md) | 26 | cuDNN 9.10.2.21 for all five workloads. Additional ViT default on 9.29.0.40. Convolution search and SDPA alternatives. |
| [Native heuristics](heuristics.md) | 24 | U-Net 96×96, batches 16 and 32, both cuDNN builds, default versus A and B. |
| [Image memory format](layout.md) | 8 | Channels-last input versus default on ResNet18 and U-Net. |
| [Explicit fallback](fallback.md) | 4 | U-Net 96×96, batch 32, fallback versus default. |
| [Larger images](unet160.md) | 6 | U-Net 160×160, batch 32, default, B and channels-last. |

Each experiment has its own matched controls. Repeated controls are kept separate. The policy comparisons within each experiment used the same device. The additional ViT version ran on the other card of the same model and is descriptive. Card clocks, cache state and concurrent work were not controlled. The first U-Net profiler capture in the five-model experiment retained a truncated kernel list. Its wall times and metrics are included, its incomplete operation sums are excluded. Short runs and test-set-based selection require independent validation before deployment.

## Findings

- On MobileNetV3 Small, the backward pass for `features.3.block.0.0` dropped from 188.8 to 51.1 µs in the profiler. Including search, median three-epoch time rose from 50.20 to 65.63 seconds.
- For U-Net at batch 32, 28 of 44 profiled graphs had more than one engine configuration across the two versions. This count includes changes in knobs. Within a build, changing the requested heuristic from the default to A or B yielded the same engine choices for these graphs. At batch 16 on 9.10.2.21, the observed 1.072× for A lacked evidence of a plan change and was excluded.
- For ResNet18, channels-last reduced median total time from 31.83 to 31.16 seconds. Mean accuracy changed from 45.00% to 43.79%. Both the speed and quality gates rejected the change.

## Explicit graph replay

For three sampled U-Net graphs at batch 32, [retune_conv.py](../../examples/retune_conv.py) tested configurations observed on both builds together with local proposals. The target was 9.10.2.21 with NVIDIA Frontend 1.35.1 and a 64 MiB workspace limit. Rebuilt plans matched PyTorch on a second random input, using FP16 tolerances of 0.002 absolute and 0.01 relative. These timings are isolated CUDA-event medians across eight repeats. They do not predict end-to-end speedup.

| Direction | Input or target | Selected engine | Passing / attempted | Median ms |
|---|---|---|---|---|
| Forward | 32×3×96×96, 32 filters of size 3×3 | 34 | 29 / 30 | 0.0963 |
| Data gradient | 32×32×96×96, 2 filters of size 1×1 | 63 | 32 / 32 | 0.1015 |
| Filter gradient | 2×32×1×1 | 16 | 32 / 32 | 0.1516 |

## Coverage

Public index discovery returned 425 rows, including 157 without a matched stable wheel combination. Of 268 candidates, 250 passed the driver's minimum-version filter. These are planning counts. Only the two named cuDNN builds on the CUDA 12.6 track were trained here. See the [matrix instructions](../../README.md#compare-cuda-and-cudnn-environments) to measure other combinations locally.

## Wheel inventory, 2026-12-17

The [CSV](matrix.csv) records all discovery rows for Linux x86-64 and CPython 3.12. For unavailable rows, the Torch columns identify the reference track, if present. A matching minor ABI and driver floor only qualify a build for runtime checks. The [catalog](catalog.json) pins the 268 candidate version tuples. It does not freeze wheel contents or transitive dependencies.

| CUDA | Trained | Candidate, unmeasured | Driver below minimum | No match |
|---|---|---|---|---|
| 11.8 | 0 | 16 | 0 | 12 |
| 12.1 | 0 | 46 | 0 | 10 |
| 12.4 | 0 | 46 | 0 | 10 |
| 12.6 | 2 | 38 | 0 | 16 |
| 12.8 | 0 | 37 | 0 | 19 |
| 12.9 | 0 | 33 | 0 | 23 |
| 13.0 | 0 | 22 | 6 | 1 |
| 13.2 | 0 | 10 | 6 | 13 |
| 13.4 | 0 | 0 | 6 | 23 |
| 13.5 | 0 | 0 | 0 | 30 |

Preview one CUDA track using the saved version selection. Use the catalog without a cuDNN override to preserve the per-build PyTorch choice.

```bash
optimize-cudnn matrix plan --catalog docs/benchmarks/catalog.json --cuda 12.6 --output runs/cu126.json
```
