"""Plan by default. Only --execute with explicit devices can start GPU jobs.

    python -m examples.campaign scale --saved
    python -m examples.campaign large --max-domain-size 256
    python -m examples.campaign sequence

Use the repository root as working directory. See docs/campaign.md.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import os
from queue import Empty, Queue
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp

from optimize_cudnn.profiles import write_json
from . import check_forest, check_survey_coverage, check_timing_coverage, knob_progress
from .campaign_inputs import TABLE, TARGET, builds, cases, describe, read, require_builds, sha, unpack_scale
from .measurement_database import ingest
from .survey_matrix import _devices, _environment, _runtimes


def plan(args):
    items = cases(args.suite, args.table, args.cases)
    spec = describe(args.suite, items)
    if args.suite == "sequence":
        if args.saved or args.exhaustive or args.max_domain_size or args.recommendations or args.until != "validate":
            raise ValueError("Sequence experiments use the layout and backend search, not a convolution sweep")
        scope = "sequence"
    elif args.saved:
        if args.suite != "scale":
            raise ValueError("--saved requires the scale suite")
        scope = "saved"
    elif args.exhaustive or args.max_domain_size is not None:
        if args.max_domain_size is not None and args.max_domain_size <= 0:
            raise ValueError("Domain size must be positive")
        scope = "all_domains" if args.exhaustive else "bounded_domains"
    elif args.recommendations:
        scope = "recommendations_and_probes"
    else:
        raise ValueError("Specify --saved, --recommendations, --exhaustive or --max-domain-size N")
    if args.suite == "scale" and args.recommendations:
        raise ValueError("The archived pool already includes probes. Use --saved or request a sweep.")
    if args.execute and (args.output_dir is None or not args.devices):
        raise ValueError("Execution requires an output directory and explicit GPU indices")
    spec.update(scope=scope, max_domain_size=args.max_domain_size, data_dir=str(args.data_dir.resolve()),
                runtimes=str(args.runtimes.resolve()), train_seed=1801, schema=1)
    if args.suite != "sequence":
        spec["forest"] = dict(max_swaps=2, beam_width=3, passes=2, warmup=2, steps=4, pairs=2,
                              recheck=2, rerank_seed=1799, rerank_pairs=5, rerank_steps=12)
    return items, spec


def _query(*args):
    result = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    return [s.strip() for s in result.stdout.splitlines() if s.strip()]


def idle(indices):
    """Fail closed if an existing compute process owns a requested physical GPU."""
    uuids = []
    for dev in _devices(indices):
        result = _query("-i", dev, "--query-gpu=uuid")
        if len(result) != 1 or not result[0].startswith("GPU-") or result[0] in uuids:
            raise ValueError(f"Cannot uniquely identify GPU {dev}")
        uuids.append(result[0])
    check_idle(uuids)
    return uuids


def check_idle(gpus):
    for gpu in gpus:
        if _query("-i", gpu, "--query-compute-apps=pid"):
            raise RuntimeError(f"GPU {gpu} is already in use. No work will be started on it.")


def distribute(items, devices, fn):
    """One queue consumer per device. Never silently discard a failed case."""
    queue = Queue()
    for item in items:
        queue.put(item)

    def worker(gpu):
        failed = []
        while True:
            try:
                row = queue.get_nowait()
            except Empty:
                return failed
            try:
                fn(row, gpu)
            except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
                failed.append(f"{row.label} ({gpu}): {exc}")
                print(failed[-1], file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        failures = [f for batch in executor.map(worker, devices) for f in batch]
    if failures:
        raise RuntimeError("\n".join(failures))


def freeze(path, spec):
    if path.exists():
        if read(path) != spec:
            raise ValueError(f"Changed experiment inputs in {path}. Use a separate output directory.")
    else:
        write_json(path, spec)


def recover_forest(folder, candidates):
    """Preserve interrupted writes, then resume only a checked race prefix."""
    if not folder.exists() or (folder / "screened.json").exists() or not any(folder.iterdir()):
        return
    trace = folder / "tree.jsonl"
    with (folder / ".search.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not trace.exists():
            # Interrupted between request publication and opening the log.
            backup = Path(mkdtemp(dir=folder.parent, prefix="incomplete-"))
            folder.rename(backup / "forest")
            return
        report = check_forest.check(folder, candidates)
        if report["status"] == "invalid":
            raise ValueError(f"Cannot resume inconsistent forest: {report['error']}")
        if report.get("partial_line"):
            backup = Path(mkdtemp(dir=folder.parent, prefix="incomplete-"))
            shutil.copyfile(trace, backup / "tree.jsonl")
            with trace.open("rb") as src, (backup / "prefix").open("wb") as out:
                for line in src:
                    if line.endswith(b"\n"):
                        out.write(line)
            (backup / "prefix").replace(trace)
        elif report.get("waiting_for") == "screened.json":
            # The final comparison is durable. Rebuild its export from raw measurements.
            check_forest._check(folder, candidates, {}, recover_export=True)


def select_finalist(folder, result):
    """Select a nonempty challenger by the independent rerank, preserving original IDs."""
    original = read(folder / "operations.json")
    with (folder / "tree.jsonl").open() as stream:
        last = json.loads(deque(stream, maxlen=1)[0])
    ranked = result["ranked"]
    if (result["stage"] != "rerank" or result["stack"] != original["stack"]
            or result["operations"] != original["operations"] or last["stage"] != "final"
            or result["previous_ranked"] != last["ranked"] or [] not in ranked
            or sorted(last["ranked"]) != sorted(ranked) or len(ranked) < 2):
        raise ValueError("Rerank is inconsistent with the original forest")
    check_forest.check_rerank(result, last["ranked"])
    best = next(active for active in ranked if active)
    rank = [r for r in last["ranked"] if r].index(best) + 1
    return dict(rank=rank, default_won=not ranked[0], challenger=best)


def verify_training(t, spec):
    """Cross-check the held-out validation against the original workload and finalist."""
    expected = read(t / "base.json")
    validated = read(t / "training/validated.json")
    result = validated["summary"]
    trials = result["training"]
    if (validated["stage"] != "training" or validated["stack"] != expected["stack"]
            or result["challenger_indices"] != read(t / "selection.json")["challenger"]
            or [r["seed"] for r in trials] != list(range(spec["train_seed"], spec["train_seed"] + 4))
            or [r["first_arm"] for r in trials] != ["baseline", "candidate", "candidate", "baseline"]):
        raise ValueError(f"Validation does not match the plan in {t}")
    for pair in trials:
        for arm in ("baseline", "candidate"):
            record = read(t / "training" / f"{pair['seed']}-{arm}.json")
            if (not record["complete_dataset"] or record["config"]["seed"] != pair["seed"]
                    or any(record[k] != expected["config"][k] for k in ("dataset", "model_fingerprint"))
                    or len(pair[arm + "_epochs"]) != 3):
                raise ValueError(f"Model, data or training settings changed in {t}")
    accepted = all(not r["reasons"] for r in trials)
    if (result["status"] != ("accepted" if accepted else "keep_default")
            or bool(validated["results"]) != accepted):
        raise ValueError(f"Validation verdict mismatch in {t}")
    return result["status"]


def verify_search(folder, item, cfg, candidates):
    request = read(folder / "request.json")
    expected = dict(width=cfg["beam_width"], passes=cfg["passes"], pairs=cfg["pairs"],
                    warmup=cfg["warmup"], steps=cfg["steps"], recheck=cfg["recheck"],
                    forest=dict(group_size=8, max_swaps=cfg["max_swaps"], seed=1729,
                                names=None, prior_path=None))
    workload = dict(model=item.model, plugin=item.plugin, shape=list(item.dims), batch_size=item.batch,
                    epochs=3, trials=4, precision="fp16", seed=1729, max_vram_fraction=.85)
    if (request["search"] != expected or request["strategy"] != "forest"
            or not request["search_only"] or request["workspace_mib"] != 1024
            or request["candidates"] != str(candidates)
            or any(request["workload"][k] != v for k, v in workload.items())):
        raise ValueError(f"Mismatch in saved forest request for {item.label}")


@dataclass
class Run:
    args: argparse.Namespace
    spec: dict
    devices: list
    python: Path
    overlay: Path | None
    directory: Path

    def target(self, item):
        return self.directory / "targets" / item.label

    def call(self, module, argv, log, gpus=()):
        command = [str(self.python), "-m", module, *map(str, argv)]
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"{','.join(gpus) or 'CPU'} {log.parent.name}/{log.name}", flush=True)
        with log.open("a", encoding="utf-8") as stream, TemporaryDirectory(prefix="oc-campaign-") as cache:
            env = _environment(",".join(gpus), TARGET, self.overlay)
            env.update(PYTHONUNBUFFERED="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            if module == "examples.parallel_validation":
                env.pop("CUDA_CACHE_PATH", None)
            else:
                env["CUDA_CACHE_PATH"] = cache
            env["PYTHONPATH"] += os.pathsep + str(TABLE.parents[1])
            print(json.dumps(command), file=stream, flush=True)
            check_idle(gpus)
            status = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
            if status.returncode:
                raise RuntimeError(f"{module} exited with {status.returncode}. See {log}")

    def capture(self, item, gpu):
        t = self.target(item)
        if not (t / "base.json").exists():
            self.call("optimize_cudnn", ["engine-capture", *item.options(self.spec["data_dir"]),
                                         "--output", t / "base.json"], t / "capture.log", [gpu])
        item.verify_capture(t / "base.json")

    def prepare(self, items):
        out = self.directory
        database = out / "survey.sqlite3"
        inputs = [self.target(r) / "base.json" for r in items]
        if self.args.suite == "scale":
            # Preserve a pristine source separately from all ongoing measurements.
            original = out / "archive"
            unpack_scale(original, items)
            database = original / "survey.sqlite3"
            for item in items:
                t = self.target(item)
                t.mkdir(parents=True, exist_ok=True)
                for name in ("base.json", "timing.sqlite3", "final.json"):
                    target = t / name
                    source = original / item.label / name
                    if not target.exists():
                        tmp = t / (name + ".copy")
                        shutil.copyfile(source, tmp)
                        tmp.replace(target)
                    elif (name == "base.json" or self.args.saved) and sha(target) != sha(source):
                        raise ValueError(f"Changed archived input {target}")
        else:
            distribute(items, self.devices, self.capture)
            # Survey only the union of actual graphs, with an isolated interpreter for each build.
            self.call("examples.survey_matrix", ["--runtimes", self.args.runtimes,
                      "--inputs", *inputs, "--output-dir", out, "--devices",
                      *range(len(self.devices)), "--stages", "captures", "--resume"],
                      out / "survey.log", self.devices)
            files = [out / "captures" / (v + ".json") for v in builds()]
            self.call("optimize_cudnn", ["survey-index", "--database", database, "--inputs", *files],
                      out / "index.log")
            report = check_survey_coverage.check(self.args.runtimes, inputs, out / "captures", database)
            write_json(out / "coverage.json", report)
            if not report["complete"]:
                raise ValueError("Missing or invalid graph captures. See coverage.json")
        freeze(out / "inputs.json", dict(database=sha(database), baselines=[sha(p) for p in inputs]))
        return database

    def tune(self, item, gpu, db):
        t = self.target(item)
        state, final, base = t / "timing.sqlite3", t / "final.json", t / "base.json"
        item.verify_capture(base)
        receipt = t / "tuned.json"
        if not self.args.saved and not receipt.exists():
            argv = ["survey-tune", "--baseline", base, "--database", db,
                    "--require-runtimes", self.args.runtimes, "--state", state, "--output", final,
                    "--repeats", 24, "--probe-engines", "--chunk-size", 64, "--workspace-mib", 1024]
            if self.args.exhaustive or self.args.max_domain_size:
                argv.extend(["--exhaustive", "--pack-small"])
            if self.args.max_domain_size:
                argv.extend(["--max-domain-size", self.args.max_domain_size])
            self.call("optimize_cudnn", argv, t / "tune.log", [gpu])
        result = check_timing_coverage.check(db, base, state, final, self.args.runtimes)
        write_json(t / "checked.json", result)
        if not result["complete"] or result["covered_builds"] != len(builds()):
            raise ValueError(f"Missing recommendations or invalid timing results in {t}")
        if self.args.exhaustive or self.args.max_domain_size:
            scope = read(final)["summary"]["cartesian"]
            if (not scope["scope_complete"] or scope["max_domain_size"] != self.args.max_domain_size
                    or self.args.exhaustive and not scope["complete"]):
                raise ValueError(f"Incomplete requested sweep for {item.label}")
        freeze(receipt, dict(final=sha(final), selected=result["selected"]))

    def forest(self, item, gpu):
        t = self.target(item)
        forest, final = t / "forest", t / "final.json"
        if not read(t / "tuned.json")["selected"]:
            write_json(t / "no_candidates.json", dict(reason="no_eligible_substitutions", case=item.label))
            return
        cfg = self.spec["forest"]
        recover_forest(forest, final)
        if not (forest / "screened.json").exists():
            argv = ["engine-validate", *item.options(self.spec["data_dir"]),
                    "--candidates", final, "--output-dir", forest, "--strategy", "forest",
                    "--max-swaps", cfg["max_swaps"], "--beam-width", cfg["beam_width"],
                    "--passes", cfg["passes"], "--step-warmup", cfg["warmup"],
                    "--step-count", cfg["steps"], "--step-pairs", cfg["pairs"],
                    "--recheck-pairs", cfg["recheck"], "--workspace-mib", 1024,
                    "--epochs", self.spec["epochs"], "--trials", self.spec["trials"], "--search-only"]
            if (forest / "request.json").is_file():
                argv.append("--resume-tree")
            self.call("optimize_cudnn", argv, t / "forest.log", [gpu])
        verify_search(forest, item, cfg, final)
        audit = check_forest.check(forest, final)
        write_json(t / "forest-coverage.json", audit)
        if not audit["complete"]:
            raise ValueError(f"Forest did not pass the audit for {item.label}")
        rerank = t / "rerank.json"
        if not rerank.exists():
            self.call("optimize_cudnn", ["engine-rerank", "--validation-dir", forest,
                      "--output", rerank, "--seed", cfg["rerank_seed"], "--step-warmup", 3,
                      "--step-count", cfg["rerank_steps"], "--step-pairs", cfg["rerank_pairs"]],
                      t / "rerank.log", [gpu])
        data = read(rerank)
        if (data["seed"], data["steps"], data["pairs"], data["warmup"]) != (
                cfg["rerank_seed"], cfg["rerank_steps"], cfg["rerank_pairs"], 3):
            raise ValueError("Rerank settings changed")
        freeze(t / "selection.json", select_finalist(forest, data))

    def sequence(self, item, gpu):
        t = self.target(item)
        argv = [*item.options(self.spec["data_dir"]), "--output-dir", t,
                "--seed", self.spec["train_seed"], "--device", "cuda:0"]
        if t.exists() and any(t.iterdir()):
            argv.append("--resume")
        self.call("examples.sequence_search", argv, self.directory / (item.label + ".log"), [gpu])
        result = read(t / "validated.json")
        if (result["stack"]["cudnn_build"] != TARGET or len(result["trials"]) != 4
                or result["model"] != item.model):
            raise ValueError(f"Sequence validation did not match the requested target for {item.label}")

    def run(self, items):
        out = self.directory
        if self.args.suite == "sequence":
            distribute(items, self.devices, self.sequence)
            write_json(out / "verdicts.json", {i.label: read(self.target(i) / "validated.json")["status"]
                                                for i in items})
            return
        database = self.prepare(items)
        distribute(items, self.devices, lambda item, gpu: self.tune(item, gpu, database))
        progress = knob_progress.check(database, TARGET, [self.target(c) / "timing.sqlite3" for c in items],
                                       [self.target(c) / "base.json" for c in items], self.args.max_domain_size)
        write_json(out / "knobs.json", progress)
        if (self.args.exhaustive or self.args.max_domain_size) and not progress["scope_complete"]:
            raise ValueError("Knob coverage check failed")
        if self.args.until == "tune":
            return
        distribute(items, self.devices, self.forest)
        targets = [self.target(i) for i in items if read(self.target(i) / "tuned.json")["selected"]]
        verdicts = {i.label: "no_eligible_substitutions" for i in items if self.target(i) not in targets}
        if not targets:
            write_json(out / "verdicts.json", verdicts)
            print("No eligible engine substitutions. Keep the defaults.")
            return
        folders = [t / "forest" for t in targets]
        jobs = [dict(source=str(t / "forest"), output=str(t / "training"),
                     rank=read(t / "selection.json")["rank"]) for t in targets]
        jobs_path = out / "validation-jobs.json"
        freeze(jobs_path, jobs)
        if self.args.until == "validate":
            self.call("examples.parallel_validation", ["--jobs", jobs_path, "--seed", self.spec["train_seed"],
                      "--resume", "--devices", *range(len(self.devices))], out / "validation.log", self.devices)
            verdicts.update({t.name: verify_training(t, self.spec) for t in targets})
            write_json(out / "verdicts.json", verdicts)
            folders.extend(t / "training" for t in targets)
        write_json(out / "measurement-counts.json", ingest(out / "measurements.sqlite3", folders))


def execute(args, items, spec):
    if args.suite != "sequence":
        require_builds(args.runtimes)
    only = None if args.suite == "large" else TARGET
    runtimes = {v: (python, overlay) for v, python, overlay in _runtimes(args.runtimes, only=only)}
    python, overlay = runtimes[TARGET]
    devices = idle(args.devices)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = dict(spec, manifest_sha256=sha(args.runtimes))
        if not (out / "plan.json").exists() and any(p.name != ".campaign.lock" for p in out.iterdir()):
            raise ValueError("Use a fresh output directory")
        freeze(out / "plan.json", spec)
        Run(args, spec, devices, python, overlay, out).run(items)


def parser():
    cmd = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cmd.add_argument("suite", choices=("scale", "large", "sequence"))
    cmd.add_argument("--table", type=Path, default=TABLE)
    cmd.add_argument("--cases", nargs="+", help="Restrict to explicitly named cases")
    cmd.add_argument("--data-dir", type=Path, default=Path("data"))
    cmd.add_argument("--output-dir", type=Path)
    cmd.add_argument("--runtimes", type=Path, default=Path("runs/history/runtimes.json"))
    cmd.add_argument("--until", choices=("tune", "forest", "validate"), default="validate")
    scope = cmd.add_mutually_exclusive_group()
    scope.add_argument("--saved", action="store_true", help="Use the archived candidate pool")
    scope.add_argument("--recommendations", action="store_true", help="All 46 builds' suggestions and engine probes")
    scope.add_argument("--exhaustive", action="store_true", help="Every setting in all reported target domains")
    scope.add_argument("--max-domain-size", type=int, help="Fully sweep domains of at most this many combinations")
    cmd.add_argument("--devices", type=int, nargs="+")
    cmd.add_argument("--execute", action="store_true", help="Start GPU jobs. Default only prints the plan.")
    return cmd


def main(argv=None):
    cmd = parser()
    args = cmd.parse_args(argv)
    try:
        items, spec = plan(args)
        print(json.dumps(dict(spec, execute=args.execute, until=args.until), indent=2), flush=True)
        if args.execute:
            execute(args, items, spec)
    except (OSError, KeyError, TypeError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        cmd.error(str(exc))


if __name__ == "__main__":
    main()
