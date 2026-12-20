# Survey cuDNN builds and test their suggestions on one GPU

Use this workflow to collect candidate engines from several cuDNN builds, time them on the machine that will run training, then reuse verified settings in another Python process. A **knob** is a named setting of an engine. An engine ID and its knobs describe a candidate for one operation graph. Engine availability and the meaning of an ID can change across builds.

| Artifact | What it records |
| --- | --- |
| Baseline JSON | The plan PyTorch executed on the target for each graph |
| Survey JSON files | Each build’s ranked suggestions, available knob ranges and query errors |
| Survey index in SQLite | Candidate provenance and distinct configurations across builds |
| Timing state in SQLite | Local measurements, rejected attempts and progress through knob ranges |
| Exported JSON | Selected settings that passed a second local numerical check |

For an alternative candidate set, rerun `survey-tune` with the same `--state`, a **new** `--output`
and `--rank 2`. This orders only eligible, rebuilt winners of individual timing chunks.
An operation with just one verified winner will be absent. Rank 2 can differ from the
second-lowest raw time. Run a separate [tree search](tree.md) for each export.

Keep the index, timing state and exported files separate. Only the exported JSON goes to `engine-run`.

To enforce a planned matrix, keep the original runtime manifest and pass it to
`survey-tune --require-runtimes path/to/runtimes.json`. The command checks the
captured builds and every input signature before timing or exporting winners.
[Coverage checks](transfer.md) can additionally verify the raw files against
the index and the measured settings against the entire proposal list.

## Start with the published index

The [RTX 2080 Ti index](benchmarks/history/README.md) covers two FP16 training shapes. Obtain it from the repository and check its digest before unpacking. Keep the resulting file separate from your local measurements.

```bash
mkdir -p runs
(cd docs/benchmarks/history && sha256sum -c SHA256SUMS)
xz -dc docs/benchmarks/history/survey.sqlite3.xz > runs/published.sqlite3
optimize-cudnn survey-report --database runs/published.sqlite3 --output runs/changes.json
```

Capture a local baseline as shown below. To reuse these observations, skip the collection and indexing sections and pass `--database runs/published.sqlite3` to `survey-tune`. Check the number of graphs with proposals. Only graphs with identical descriptors can reuse the recorded suggestions. You can collect new shapes independently.

## Capture the target operations

Run the Bash examples from the repository root with the target virtual environment active. Follow the [engine setup guide](engines.md) for CUDA-enabled PyTorch, torchvision, cuDNN 9, NVIDIA Frontend, headers and a C++17 compiler. This example assumes a Linux x86-64 CUDA 12.6 environment at `.venv` with cuDNN 9.10.2.21. Use the exact four-part build from `optimize-cudnn info` for your environment.

```bash
r=runs/survey
build=9.10.2.21
python examples/survey_native.py --policy default --expected-build "$build" \
    --output "$r/baseline.json"
```

The example uses synthetic FP16 training inputs for MobileNetV3 Small at 32×32, batch 128, and U-Net at 96×96, batch 32. Each model warms up once and records the next forward and backward step. To use your own workload, capture a default step with [`engine-capture`](engines.md#1-collect-proposals) and use its output as the baseline. The tuner checks a baseline’s recorded stack against the active stack. Raw native plan lists lack this evidence, so prefer a capture with stack metadata.

For a single build you can survey the baseline directly. For multiple builds, use the matrix example in the next section instead of this command.

```bash
optimize-cudnn survey-capture --inputs "$r/baseline.json" \
    --expected-build "$build" --output "$r/captures/$build.json" --resume
```

`survey-capture` queries A, B and FALLBACK separately and records their candidate order. It also asks cuDNN for engine knob ranges. This stage uses graph descriptors and does no candidate timing. Include all desired shape files after `--inputs` in one invocation. Repeating the command with `--resume` checks the runtime, Frontend version and ordered graph signatures before continuing a partial checkpoint or accepting a finished file. Inspect the report for missing domains or query errors. A partial survey returns a nonzero exit status.

## Collect suggestions from other builds

[prepare_history.py](../examples/prepare_history.py) reads the [wheel inventory](benchmarks/matrix.csv). With no download flag it lists the selected CUDA and PyTorch tracks locally.

```bash
python examples/prepare_history.py --build 9.10.2.21 9.29.0.40
```

Provide an existing compatible Python executable for every PyTorch track in that listing. Each environment needs the project’s benchmark and Frontend dependencies plus matching CUDA headers. The following optional command downloads two wheel overlays, verifies wheel sizes and SHA-256 digests, extracts the cuDNN libraries, headers and metadata into a private cache, then writes the interpreter map.

```bash
python examples/prepare_history.py --build 9.10.2.21 9.29.0.40 \
    --download --python 2.14.1=.venv/bin/python \
    --cache-dir .matrix/history/overlays --output "$r/runtimes.json"
```

Each build has its own cache directory. Reuse checks the cached file hashes. Use a fresh cache if verification fails. Omitting `--build` selects the entire snapshot, which requires additional interpreters and substantial disk space. The helper leaves the Python environments and system libraries unchanged.

Alternatively, write a trusted local map yourself. Each entry specifies a Python executable and optionally an extracted wheel root containing `nvidia/cudnn/lib` and distribution metadata. Relative paths in a hand-written map start at the map’s parent directory. Omitting `overlay` selects that interpreter’s installed cuDNN.

```json
{
  "9.10.2.21": {"python": "/project/.venv/bin/python"},
  "9.29.0.40": {"python": "/project/.venv/bin/python", "overlay": "/project/overlays/9.29.0.40"}
}
```

[survey_matrix.py](../examples/survey_matrix.py) starts fresh processes and writes JSON and logs under each stage directory. It checks the loaded cuDNN build before and after collection.

```bash
python examples/survey_matrix.py --runtimes "$r/runtimes.json" \
    --inputs "$r/baseline.json" --output-dir "$r" --devices 0 \
    --stages captures default search --resume
```

Use `--devices 0 1` for two visible GPUs. The runner assigns one worker per device. Device indices are relative to `CUDA_VISIBLE_DEVICES`. The default stage, `captures`, surveys the supplied inputs. The optional `default` and `search` stages run the fixed synthetic models in [survey_native.py](../examples/survey_native.py) with PyTorch convolution benchmarking disabled and enabled, respectively. These stages report the plans actually executed after warmup. They do not follow custom `--inputs` shapes. A failed stage leaves its log and causes a nonzero exit code. Other stages can finish. On resume, native outputs must pass policy, graph and runtime checks.

## Index the observations

```bash
optimize-cudnn survey-index --database "$r/index.sqlite3" \
    --inputs "$r"/captures/*.json "$r"/default/*.json "$r"/search/*.json
optimize-cudnn survey-index --database "$r/index.sqlite3"
```

Omit globs for stages you skipped. The second command prints the stored counts. Each file imports as one transaction. Reimporting identical bytes is safe. The index accepts one source per build and kind (`capture`, `default`, `search`). A changed source of the same kind or a different stack for an existing build needs a fresh index. Query errors remain in the coverage table. A suggestion may appear at many ranks or across many builds. The unique candidate count groups by graph signature, engine ID and all knob values.

## Remeasure on the target

Return to the target environment with PyTorch convolution benchmarking disabled. The default pass processes every distinct proposal matching a baseline graph. It ignores unrelated graph signatures. No candidate cap applies to this historical pass.

```bash
tune=(--baseline "$r/baseline.json" --database "$r/index.sqlite3"
      --state "$r/target.sqlite3" --device cuda:0 --repeats 24
      --workspace-mib 64 --max-vram-fraction 0.85 --chunk-size 64)
optimize-cudnn survey-tune "${tune[@]}" --output "$r/winners.json"
```

The tuner reconstructs the operation with synthetic tensors using the captured dimensions and strides. It measures the target’s default plan first in each new chunk, checks candidate outputs against PyTorch, then measures eligible plans with CUDA events. The fastest passing plan in a chunk must beat its paired default, rebuild locally and match another input before it can be exported. Unsupported plans, workspace limits and numerical failures are recorded separately. `--min-speedup` filters exports using the ratio of baseline time to candidate time. It does not reduce the number of trials.

State reuse is automatic. The key includes the target GPU and software stack, Frontend version, repetition count, workspace cap and allocator fraction. A changed default engine for an existing graph and target requires a fresh state file. The default state path replaces the output suffix with `.sqlite3`. With an explicit state path, changing the output filename or export filter reuses saved trials. Importing more builds into the index lets a later pass test newly observed configurations.

## Probe every queryable engine

Pass `--probe-engines` to `survey-tune` to also try the first combination in every recorded engine range on the target build. Already measured combinations are skipped. Some first combinations are unsupported. This pass only samples each engine. Add `--exhaustive` to continue through the remaining combinations.

With `--exhaustive --max-domain-size 256`, the sweep covers **all** combinations of each
graph and engine whose Cartesian product contains at most 256 points. Larger domains remain
in the full denominator. The option leaves the historical proposal pass and any first-point
probes unchanged. Raise or remove the limit to continue with the same timing state.
`summary.cartesian.scope_complete` refers to the selected size range. Only `complete` covers
all queryable target domains. See the [offline progress audit](campaign.md) for an example.

To see changes between consecutive releases and the builds and modes that returned each selected setting, run `survey-report` with the survey index and the exported winners. The counts for first-choice changes and membership changes are separate. A comparison skips gaps or partial captures.

```bash
optimize-cudnn survey-report --database "$r/index.sqlite3" \
    --winners "$r/winners.json" --output "$r/origins.json"
```

Some older cuDNN 9 releases cannot serialize execution plans. Native capture then tracks backend descriptors during warmup to associate each observed engine with its exact convolution. This lets old releases contribute proposals. Replay still needs a target that supports execution-plan serialization.

## Pilot a Cartesian search

The optional `--exhaustive` pass follows the historical pass. It walks the Cartesian product of the **target build’s recorded knob ranges**, starting with the smallest domains across selected graphs. A combination of individually valid knob values can still fail to build. The product can be enormous. Start with a unique graph signature from the baseline and a small chunk budget.

```bash
sig=$(python -c 'import json, sys
print(json.load(open(sys.argv[1]))["plans"][0]["signature"])' "$r/baseline.json")
optimize-cudnn survey-tune "${tune[@]}" --signature "$sig" \
    --exhaustive --max-chunks 3 --output "$r/pilot.json"
```

Repeat the command to continue. `--max-chunks` covers only the Cartesian part of this invocation. Omitting it continues through all recorded ranges for selected graphs. SQLite commits the measured candidates and cursor together. An interruption can repeat the current uncommitted chunk. Previously recorded alternatives are skipped, including overlaps with the historical pass.

With `--exhaustive --pack-small`, multiple small ranges for the same graph share a paired baseline. A small range has at most `--chunk-size` combinations. The sweep visits these ranges before larger ones. You can switch packing on or off when resuming. Monitor time and free disk space for long runs. Some reported ranges contain trillions of combinations and many combinations cannot execute.

Inspect `summary.cartesian.visited`, `total`, `graphs_with_domains` and `complete`. Visited positions include duplicates and failed attempts. Completion covers the recorded ranges only. Check `summary.statuses` for outcomes. To export all selected graphs after a pilot, rerun the historical command with the same state and no signature filter.

## Validate an engine set in training

Treat the JSON from `survey-tune` or `engine-tune` as provisional. Starting with version 0.5.0, each GPU interval covers a graph of at least eight consecutive calls. Three intervals are timed per candidate. The repeat count is a minimum. Candidates must pass numerical checks before and after capture. Unsupported captures are excluded from ranking. Older measurements use a different cache key and must be timed again. The historical proposal DB remains usable.

```bash
optimize-cudnn engine-validate --candidates "$r/winners.json" \
    --model mobilenet_v3_small --shape 32x32 --batch-size 128 --precision fp16 \
    --data-dir data --download --workspace-mib 64 --output-dir "$r/mobile-check"
```

Use a fresh directory per workload. Both classification and segmentation tasks are supported. Only the local target runtime is needed. Set the same workspace allowance as for tuning. The command performs these checks.

1. Measure eager PyTorch operations in alternating ABBA and BAAB blocks. The controls use the original plan with enough reserved workspace for either arm. Verify execution counts, layouts and numerical results. By default at least four of six rounds must favor the candidate on both clocks. Both median speed ratios must reach 1.05.
2. Restore model parameters, buffers, optimizer state and random seeds before each profile of the same training minibatch. Separate candidates that affect the same layer and phase. Require consistent speedups in the actual layers with matching native plan traces and no regression in any affected layer's median. Unmapped operations cannot pass.
3. In separate processes run three full epochs per arm and seed. Four seeds are the default. The first arm for each seed is baseline, candidate, candidate, baseline. Every seed must run faster in total with clean replay evidence and at most 0.01 absolute loss in test accuracy or mean IoU. These bounds are configurable. Look at individual runs before extrapolating to a new model.

Inspect `operators.json`, `layers.json`, the intermediate `screened.json`, the benchmark records and `validated.json`. When `summary.status` is `keep_default`, the validated list is empty. Keep your normal training command. Only use the following command when the result is `accepted`.

## Check actual replay

```bash
optimize-cudnn engine-run --engine-db "$r/mobile-check/validated.json" \
    --stats "$r/replay.json" -- train.py
```

Use your own training script in a fresh process. The runtime checks the live stack, graph, original engine, replacement configuration and workspace. A graph with no matching recipe follows PyTorch’s default path. Inspect `executions`, `failures` and `errors`. A prepared plan alone does not prove that a replacement executed.

This workflow covers supported dense FP16 and FP32 eager 2D convolutions with FP32 accumulation. Forward, input gradient and weight gradient have independent signatures. Other operators, unavailable engines and graph variants absent from the captures can remain uncovered. An engine measured in isolation does not establish training speed or model quality. Use [paired training comparisons](engines.md#4-compare-actual-training) with matching seeds and held-out data before choosing settings for regular use.
