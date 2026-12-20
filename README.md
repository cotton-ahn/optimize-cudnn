# optimize-cudnn

Measure and apply PyTorch training policies on the GPU you actually use. The first target is Turing, including the RTX 2080 Ti. The same workflow can benchmark other NVIDIA GPUs. A comparison can legitimately select the default policy.

**[한국어 사용법](docs/ko.md) · [RTX 2080 Ti measurements](docs/benchmarks/README.md) · [Example workload](examples/custom_model.py)**

The [expanded survey](docs/benchmarks/scale/README.md) covers 402 unique operation graphs and 41,842
distinct proposals from 46 cuDNN builds. [Plan larger inputs and multi-start searches](docs/campaign.md)
or [compare attention and recurrent execution paths](docs/sequence.md) from the repository root.
`python -m examples.campaign scale --saved` prints a plan without starting GPU jobs.

## Per-operation engine replay

To choose replacements by **whole-model training time**, try [sequential beam search](docs/tree.md)
with `engine-validate --strategy tree`. Each decision keeps or changes one convolution plan.
Use `--strategy forest --max-swaps 2` to run independent beams from multiple starts
and measure every single replacement and pair. Use `--strategy sparse` for subsets alone.
Check saved progress over SSH with `python examples/search_status.py runs/my-search`.
Use `engine-rerank` to repeat the final comparison on a fresh batch.
See [cross-model transfer](docs/transfer.md) to enforce a complete cuDNN version list,
build a measurement database, compare predicted combinations and validate them on multiple GPUs.
Use `engine-ablate` to check individual switches around the resulting combination.
The default `screen` strategy still uses the operator and layer thresholds below.

Version 0.5.0 times repeated GPU operations with CUDA Graphs. Run [`engine-validate`](docs/survey.md#validate-an-engine-set-in-training) to screen provisional results through paired PyTorch calls, layer profiles and held-out training comparisons. The command keeps the default if any paired run fails its speed, quality or replay checks. See the [9.29.0.40 measurements](docs/benchmarks/validation/README.md).

The [46-build survey](docs/benchmarks/history/README.md) includes a downloadable SQLite index with 14,895 distinct candidate settings across 142 convolution graphs on an RTX 2080 Ti. You can [retest the suggestions on your own GPU](docs/survey.md), resume a search across knob ranges and inspect the origin of each winner.

[Capture, tune and replay actual cuDNN engines](docs/engines.md) in stock PyTorch convolution training on Linux. Collect proposals across builds, measure them offline on the target GPU, then run a fresh process with a local database. The script can use any model with a matching operation. See the [two-build measurements](docs/benchmarks/replay/README.md).

```bash
optimize-cudnn engine-run --engine-db runs/engines.json --stats runs/usage.json -- train.py
```

## Install

Use an existing environment with CUDA-enabled PyTorch and its matching torchvision. The base package keeps your PyTorch installation. The benchmark extra supplies the model and dataset dependencies. The source release is available from GitHub.

```bash
git clone https://github.com/cotton-ahn/optimize-cudnn.git
cd optimize-cudnn
python -m pip install '.[bench]'
optimize-cudnn info
optimize-cudnn list
```

For an environment with SSH access to the repository, a direct install also works.

```bash
python -m pip install 'optimize-cudnn[bench] @ git+ssh://git@github.com/cotton-ahn/optimize-cudnn.git'
```

## Tune one workload

```bash
optimize-cudnn tune --model resnet18 --shape 32x32 --batch-size 128 \
  --precision fp16 --download --output-dir runs/resnet --activate
optimize-cudnn run --model resnet18 --shape 32x32 --batch-size 128 \
  --precision fp16 -- train.py
```

The first command trains each candidate for three epochs on each of two seeds. It writes one JSON per seed, `report.json`, `summary.md` and `profile.json`. The second command runs **your own training script** under the chosen policy. Specify the actual workload, precision and device. The launcher does not create your model, change your optimizer or enable mixed precision. Use `--profile-file runs/resnet/profile.json` for a particular profile. Installing a wheel alone has no process-wide effect.

## Inspect cuDNN's choices

On Linux with cuDNN 9, add a C++17 compiler and CUDA headers. For CUDA 12, the optional `native-cu12` extra supplies compiler headers. Match their minor version to your runtime where possible, for example `python -m pip install 'nvidia-cuda-nvcc-cu12==12.6.*'` for CUDA 12.6.

```bash
optimize-cudnn tune --model unet --shape 96x96 --batch-size 16 \
  --batch-size 32 --devices cuda:0 cuda:1 --workers 2 --precision fp16 \
  --engine-trace --cuda-step-timing --policy heuristic-a --policy heuristic-b \
  --policy cudnn-benchmark --download --output-dir runs/pet
```

The experimental adapter compiles `heuristics.cpp` in a temporary directory and loads it before PyTorch. It intercepts the cuDNN 9 backend attribute for the requested heuristic mode. The adapter leaves explicit fallback requests intact. PyTorch still filters plans and handles workspace, precision and determinism. The symbols remain loaded in that process. Use a fresh process per policy because PyTorch can cache plans. A process which has already imported torch cannot activate the native adapter on demand.

The `--engine-trace` flag records successful cuDNN backend execution plans only during the extra profiler step. Reports include graph signatures, engine IDs, knob choices and counts. Binary plan payloads are excluded. A successful mode change can still lead to an identical plan. Native promotion requires positive override counts and an observed configuration change on a shared graph in each seed. Missing headers, unsupported attention kernels and out-of-memory trials are recorded. Backend calls that bypass these symbols, including non-cuDNN attention and GEMM paths, may appear only in the PyTorch profiler.

The JSON report contains `comparisons[].kernel_analysis`. Its layer and operation tables reference zero-based variant, kernel and signature indices. Each comparison sums correlated launch durations within a step, then takes medians over matched seeds. Incomplete steps are excluded from these sums. They are diagnostic and can overlap. Use end-to-end training time for deployment decisions.

## Measure and compare

```bash
optimize-cudnn suite --model resnet18 --shape 32x32 --batch-size 64 \
  --precision fp16 --download --data-dir data \
  --output-dir runs/resnet --trace-dir runs/traces

optimize-cudnn analyze runs/resnet --output runs/report.json \
  --write-profile runs/profile.json --markdown runs/report.md
```

`suite` starts a fresh process for each policy and seed and always includes the `default` baseline. Omit `--model` to run the built-in shape and batch grid. Repeat `--policy` to test extra policies, such as `cudnn-benchmark-all` or `cudnn-off`. Repeat `--shape` or `--batch-size` to override the grid for a model. With `--devices cuda:0 cuda:1`, each workload and its baseline stay on the same GPU.

| Workload | Data and held-out metric |
| --- | --- |
| `resnet18`, `mobilenet_v3_small`, `vit_tiny` | CIFAR-100 official train and test splits. Top-1 accuracy. |
| `unet` | Oxford-IIIT Pet official trainval and test splits. Binary foreground/background mean IoU with ambiguous trimap pixels ignored. |
| `gpt_small` | WikiText-2 train and test splits. Next-token perplexity with vocabulary fitted on the training corpus. |

CNN stems are adapted for small images. ViT dimensions must be multiples of the 8-pixel patch size. The dataset loader prepares image sizes and masks before timed training and caches them on disk. Language data uses word tokens and an end-of-line token. Files can be prepared locally and passed via `--data-dir`. CIFAR-100 expects `cifar-100-python/`, Oxford-IIIT Pet expects the torchvision `oxford-iiit-pet/` layout and WikiText-2 expects `wikitext-2/wiki.train.tokens` and `wikitext-2/wiki.test.tokens`.

The suite uses two trials with three epochs each. It alternates policy order between seeds. Use `--resume` to recheck and retain compatible successful built-in records. Custom factories run again because their dependencies are opaque. Epoch wall time includes the first training pass, host-to-device transfers and data loading. `--cuda-step-timing` also measures elapsed intervals on the CUDA stream. Optional Chrome traces are captured in a separate training step after evaluation. Kernel names and their profiler correlations describe observed launches. The VRAM limit controls the PyTorch allocator. CUDA library allocations and other processes can also consume device memory.

The image models can also test `channels-last`. A scoped input hook converts the first 4D image tensor to channels-last memory layout and leaves the weights intact. To bind directly, pass `module=your_model` to `adaptive`. Otherwise a temporary discovery hook waits for the measured architecture and shape. A different module tree will not match.

The report ranks the median of trial totals over all three measured epochs, including the first-epoch algorithm search. It reports each epoch and compares held-out quality by matched seed.

For a single case use `bench` with the same options, one `--policy` and `--output result.json`. `--train-limit` and `--eval-limit` are useful for smoke tests. By default `analyze` excludes limited datasets from profile promotion. For a checkout example, run `python -m optimize_cudnn suite --model examples.custom_model:build --shape 32x32 --batch-size 64 --output-dir runs/custom`. A workload plugin can be specified as `--model my_module:build` with explicit shape and batch size. The callable receives `shape`, `batch_size`, `data_dir`, `seed`, `workers`, `download`, `train_limit`, `eval_limit`, `cache_dir` and `pin_memory` as keywords and returns a `Workload` with model, train/evaluation loaders, task and dataset identity.

## Compare CUDA and cuDNN environments

```bash
optimize-cudnn matrix plan --discover --output runs/plan.json

optimize-cudnn matrix run --discover --suite --cuda 12.6 --cudnn bundled --cudnn 9.29.0.40 \
  --output-dir runs/matrix -- \
  --model resnet18 --shape 32x32 --batch-size 64 --precision fp16 --data-dir data

optimize-cudnn analyze runs/matrix --output runs/matrix-report.json
```

The offline plan uses a snapshot of PyTorch–CUDA tracks. Discovery queries official PyTorch wheel metadata and NVIDIA's PyPI distributions to choose the newest stable compatible PyTorch for each combination visible to the current platform and Python. The Linux runner provisions isolated environments and records a manifest and a log per run. Candidate eligibility depends on published wheels, CUDA family, driver, PyTorch's cuDNN ABI and a runtime preflight. CUDA 13 combinations can require a newer driver even on a card with SM 7.5 support. [NVIDIA support matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html) · [PyTorch release compatibility](https://github.com/pytorch/pytorch/blob/main/RELEASE.md)

With `--suite` the runner compares policies for each cell. Without the flag it runs one `bench` per cell. Repeat the original command with `--resume-manifest runs/matrix/matrix-.../manifest.json` before the separator to retry unfinished cells. The runner checks the original selection, software, arguments, environment and result digests. Keep the output and environment directories. If the public indexes change, discovery may yield a different plan. Use a pinned catalog for long campaigns. Pass suite options such as `--policy` and `--trials` after the separator. Successful cells can be relaunched on the same host using the generated manifest.

Use `--catalog` for a JSON document with `tracks`. Each track takes `cuda`, `torch`, `torchvision`, `bundled_cudnn` and an optional `cudnn` list (versions and the string `bundled`). Set `torch_index` for a custom PyTorch wheel index. A local catalog can supply an absolute `python` for an existing PyTorch virtual environment. The runner makes an isolated copy. Set `runtime_roots` to map full cuDNN build versions to extracted wheel roots containing `nvidia/cudnn/lib` and matching `.dist-info` metadata. Provide any native headers inside the source environment. Keep matrix environments on a filesystem with space for several CUDA and PyTorch wheels.

## Apply a measured policy

```bash
optimize-cudnn run --profile-file runs/profile.json \
  --model resnet18 --shape 32x32 --batch-size 64 --precision fp16 -- train.py
```

Equivalently, wrap a training entry point in `with optimize_cudnn.adaptive(model="resnet18", shape=(32, 32), batch_size=64, precision="fp16", profile=Path("runs/profile.json")):`. `analyze --activate` saves a user-local default. Installing the package makes the commands and API available. The launcher and context manager activate the profile inside the training process.

Profile entries use an exact workload, GPU, driver, software and baseline-backend-settings match. The default thresholds require three epochs, at least two distinct matched seeds, 5% improvement and at most one percentage point of accuracy or mIoU loss, or a 1% perplexity increase. Missing matches use PyTorch's default policy. An alternative CUDA/cuDNN environment appears in the report. Start the paired environment with `optimize-cudnn run --matrix-manifest <manifest.json> --matrix-cell <number>` and the workload/profile options shown above. PyTorch exposes convolution search and attention backend selection through public settings. These settings are process-wide during the scope. Avoid concurrent training in the same interpreter. Activation updates the measured pairs in `~/.config/optimize-cudnn/profile.json` by default. Unrelated entries are retained. Set `OPTIMIZE_CUDNN_PROFILE` to override the path. Running the script with plain Python bypasses the launcher. [PyTorch backend settings](https://docs.pytorch.org/docs/stable/backends)

### Explicit cuDNN engine selection

```bash
python -m pip install '.[frontend]'
python examples/retune_conv.py runs/pet/report.json --group 0 --graph 0 --output runs/recipe.json
```

This example takes a recorded single-op convolution (forward, data gradient or filter gradient), builds a fresh cuDNN graph and tests engine configurations observed on older and newer runtimes alongside local candidates. It checks scratch outputs against PyTorch and verifies replay on new random tensors. Select the index from `comparisons[group].kernel_analysis.execution_plans`. The example handles ungrouped 2D FP16/FP32 convolutions. For other graph types, `observed_configs(comparison, signature)` returns proposals for the graph-agnostic tuner. Engine IDs are local to a runtime and graph. Always revalidate proposals on the target GPU. Microbenchmark winners do not automatically replace training layers.


For custom operations with a cuDNN Frontend graph, install `.[frontend]`. Construct the graph and a tensor variant pack with scratch outputs. Call `autotune_plan(graph, pack, references, signature=...)` from `optimize_cudnn.frontend` with trustworthy reference tensors for every output. It checks outputs and times supported candidates within the workspace cap. Persist the returned `PlanRecipe.to_dict()`, build a fresh graph and use `with prepare_plan(graph, pack, recipe, signature=...) as execute: execute(pack)`. The signature must identify the operation, shapes, strides, dtype, and graph parameters. To evaluate engine settings from an older runtime, pass `engine_configs=[(old_recipe.engine_id, old_recipe.knobs)]` to a fresh tuning run. The current runtime must accept the configuration and pass numerical checks on the supplied references. Build each forward and gradient graph explicitly when integrating a custom PyTorch op.

The low-level Frontend example runs on a caller-owned graph. Use the separate engine replay workflow above for stock PyTorch layers. A runtime can replay engines only if its installed cuDNN supports their graph and configuration. [NVIDIA Frontend plan API](https://docs.nvidia.com/deeplearning/cudnn/latest/utilities/python_graph_and_execution_backends.html)

See [WORKLOG.md](WORKLOG.md) for implementation decisions and the runs performed on the RTX 2080 Ti server.
