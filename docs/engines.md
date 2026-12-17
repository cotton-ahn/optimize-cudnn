# Choosing and reusing a cuDNN engine per operation

For ranked recommendations from multiple cuDNN releases, uncapped historical proposals and resumable manual engine searches, see [Survey cuDNN builds](survey.md).

The opt-in engine path works with ordinary eager PyTorch 2D convolutions on Linux using the cuDNN 9 backend. It covers forward, input gradient and weight gradient separately. The key includes the full serialized operation graph, tensor strides, alignment, data types and convolution parameters. The database also records the original engine, the replacement engine, all knob values, workspace and runtime identity. Model names are unnecessary at replay time.

Use the measured policy commands (`suite`, `tune`, `run`) separately. Those choose one setting for a workload. `engine-tune` measures each captured convolution independently. No three-epoch or cold-start threshold is used to discard a fast operation.

## 1. Collect proposals

Use a virtual environment with CUDA-enabled PyTorch, matching torchvision, cuDNN 9 headers, CUDA headers, a C++17 compiler and NVIDIA cuDNN Frontend. For the tested CUDA 12.6 stack install from the checkout:

```bash
python -m pip install '.[bench,frontend]' 'nvidia-cuda-nvcc-cu12==12.6.*'
args=(--model mobilenet_v3_small --shape 32x32 --batch-size 128 --precision fp16 --data-dir data)
optimize-cudnn engine-capture "${args[@]}" --download --output runs/default.json
optimize-cudnn engine-capture "${args[@]}" --search --output runs/search.json
```

Each capture starts a new process, warms up the first minibatch and records the next training step on the same batch. `--search-all` requests uncapped PyTorch convolution search. Use `--plugin module:callable` with a workload factory to capture custom models. Repeat in other isolated cuDNN environments with distinct output files. Only the target runtime supplies the baseline. Other files supply proposed engine IDs and knob settings, which must build, time and pass numerical checks on that target. The application never copies or swaps cuDNN libraries.

## 2. Tune once, offline

```bash
optimize-cudnn engine-tune --baseline runs/default.json \
  --proposals runs/search.json --max-candidates 48 --explore-limit 12 \
  --repeats 24 --workspace-mib 64 --output runs/engines.json
```

Append additional capture files to `--proposals`. To study a single graph use `--signature` with a unique SHA-256 prefix. The output checkpoints after each graph. Use `--resume` with the same input files and settings to continue. The output stores timings, errors, baseline, candidate source and the selected recipe. `--explore-limit` adds direct samples from supported engine/knob domains outside heuristic enumeration. The default is zero. The budget favors the baseline and observed proposals, then direct samples, then local heuristic plans. Unsupported attempts may be recorded in addition to the timing budget. This is bounded exploration.

On dense FP16 or FP32 tensors the tuner reconstructs captured 2D cross-correlations with FP32 accumulation. It uses synthetic tensors with the observed dimensions and strides, compares candidate outputs against PyTorch, and times accepted configurations with CUDA events. Winners have to rebuild and reproduce another input. FP16 checks use absolute tolerance 0.002 and relative tolerance 0.01. A winner must beat the observed default on the same graph. Use measured quality on your dataset before trusting a database for training.

## 3. Run a different Python process

```bash
optimize-cudnn engine-run --engine-db runs/engines.json --engine-min-speedup 1.10 \
  --stats runs/replay.json -- train.py
```

No model, shape or batch flags are needed. Repeat `--engine-db` to combine reports from the same setup. With overlapping signatures the fastest measured matching recipe wins. The optional 1.10 threshold selects measured speed ratios of at least 1.10. The default 1.0 keeps all faster verified recipes. The workspace cap applies to each replacement plan. PyTorch allocates at least the original workspace so it can still execute its own plan. Total VRAM use also includes model state, PyTorch caches and other allocations.

Alternatively, put this at the top of your script, **before importing torch** or packages that import it:

```python
import optimize_cudnn

session = optimize_cudnn.enable("runs/engines.json", min_speedup=1.10)
import torch

# Run your unchanged training loop here.
print(session.stats())
```

To set a default for the current GPU and software stack, use `optimize-cudnn engine-install --engine-db runs/engines.json --engine-min-speedup 1.10`. This explicitly replaces the profile for that stack under `$XDG_CONFIG_HOME/optimize-cudnn/engines` (normally `~/.config/optimize-cudnn/engines`). Subsequently use `optimize_cudnn.enable()` or `optimize-cudnn engine-run -- train.py`. Installation and ordinary Python execution without either entry point leave training unchanged.

The native module builds in a temporary directory on startup. While PyTorch is querying the workspace for a newly constructed plan, the module checks the live graph, original engine, settings and runtime. It constructs a second plan from the live cuDNN graph using the measured engine and knob values and checks the resulting descriptor and workspace. PyTorch still builds its usual plan. Replay keeps cuDNN benchmarking off and performs no candidate timing. The steady-state execution path is native. A successful build increments `prepared`. Only successful substituted launches increment `executions`. An unknown graph follows the original path. A failed build leaves the original plan in place. Inspect `failures` and `errors`. Hardware and execution errors can still propagate.

Use trusted local records. No kernel binaries or user-provided serialized execution plans are loaded. A mismatch between an explicit database and the runtime stops registration. Use one session per fresh process, one selected GPU, a fixed backend configuration and normal eager execution. Close only after training threads finish. PyTorch caches plans and workspace sizes. Start another process when changing settings or switching databases. CUDA graphs, compilation, distributed training, arbitrary handle sharing and active backend setting changes are unvalidated. Other operations, including attention, have no per-engine replay here.

## 4. Compare actual training

```bash
for seed in 1729 1730; do
  common=("${args[@]}" --seed "$seed" --epochs 3 --workers 2 --engine-trace --cuda-step-timing)
  optimize-cudnn bench "${common[@]}" --output runs/base-"$seed".json
  optimize-cudnn bench "${common[@]}" --policy cudnn-benchmark --output runs/search-"$seed".json
  optimize-cudnn bench "${common[@]}" --engine-db runs/engines.json --engine-min-speedup 1.10 \
    --output runs/db-"$seed".json
done
optimize-cudnn engine-report --baseline runs/base-17*.json --search runs/search-17*.json \
  --replay runs/db-17*.json --output runs/comparison.json --markdown runs/comparison.md
```

Compare equal seeds, GPU, data and settings. Epoch 1 includes first-use costs inside training. Epochs 2–3 estimate repeated training. The tuning report separately contains offline tuning time. Replay reports setup time outside the epochs. A profiler step after evaluation verifies which plans actually executed. The comparison rejects zero replay executions. A fast layer alone does not establish whole-model gains. Check per-seed test metrics and rerun longer training for convergence.

The opt-in test `OPTIMIZE_CUDNN_GPU_TEST=1 python -m pytest -q -rs tests/test_engine_e2e.py` uses local CIFAR-100, the tested MobileNet signature and a separate small module, including an unseen batch size. It skips when the target graph is absent or has no faster verified option.
