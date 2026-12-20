"""Export an engine-validate tree run offline.

    python examples/tree_report.py runs/my-tree --output switches.csv

Negative changes mean shorter training steps with that switch enabled.
Context contrasts come from adaptive branches. Ablations hold all other
final switches fixed. Neither is an additive saving or an approval test.
Approval means membership in the combination that passed full training.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from optimize_cudnn.engine_search import decisions
from optimize_cudnn.engine_tuning import _config, _describe
from optimize_cudnn.engine_validation import _last_race


def _compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _inferred_modules(profile):
    """Use the baseline profiler for display labels only, never for replay."""
    matches = {}
    uses = Counter()
    for plan in profile.get("execution_plans", []):
        try:
            mode, (x, w, y), attrs, groups = _describe(plan["graph"])
        except (ValueError, KeyError, TypeError):
            continue
        sites = {}
        for name, layer in profile.get("layers", {}).items():
            if layer["type"] not in {"Conv2d", "ConvTranspose2d"}:
                continue
            inputs = layer.get("input_signatures", [])
            src = y if layer["type"] == "ConvTranspose2d" else x
            if (len(inputs) == 1 and inputs[0] and inputs[0][0].get("shape") == src["dim"]
                    and layer.get("parameters", {}).get("weight") == w["dim"]
                    and all(layer.get("settings", {}).get(k) == v for k, v in dict(attrs, groups=groups).items())):
                sites[name, mode] = layer["calls"]
        uses.update(sites.keys())
        if sum(sites.values()) == plan["calls"]:
            matches[plan["signature"]] = sites
    return {sig: "|".join(sorted(name for name, _ in sites)) for sig, sites in matches.items()
            if all(uses[key] == 1 for key in sites)}


def _tensors(graph):
    node, = graph["nodes"]
    dims = {t["name"]: t["dim"] for t in graph["tensors"]}
    return {k: dims[node[k]] for k in ("X", "W", "Y", "dX", "dW", "dY") if k in node}


def rows(folder):
    def load(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    request = load("request.json")
    screened = load("screened.json")
    if request.get("strategy") not in ("tree", "forest", "sparse", "transfer") or screened.get("stage") != "tree":
        raise ValueError("Expected engine-validate tree, forest or sparse results")
    config = request["workload"]
    operations = load("operations.json")["operations"]
    selected = set(screened["summary"]["selected"])
    if {operations[i]["signature"] for i in selected} != {r["signature"] for r in screened["results"]}:
        raise ValueError("Search and challenger signatures disagree")
    with (folder / "tree.jsonl").open(encoding="utf-8") as history:
        switches = decisions(operations, map(json.loads, history), selected)

    approved = None
    if (folder / "validated.json").exists():
        validation = load("validated.json")
        approved = {r["signature"] for r in validation["results"]}
        expected = screened["results"] if validation["summary"]["status"] == "accepted" else []
        if approved != {r["signature"] for r in expected}:
            raise ValueError("Approval and challenger signatures disagree")
    audit = {}
    if (folder / "ablation.json").exists():
        for item in load("ablation.json")["results"]:
            i = item["operation"]
            if item["signature"] != operations[i]["signature"] or item["in_challenger"] != (i in selected):
                raise ValueError("Ablation and challenger differ")
            audit[i] = item

    # Early tree runs omitted tensor shapes from operations.json.
    baseline = next(iter(sorted(folder.glob("*-baseline.json"))), None)
    profile = (load(baseline.name).get("profile") or {}) if baseline else {}
    labels = _inferred_modules(profile)
    graphs = {p["signature"]: p["graph"] for p in profile.get("execution_plans", []) + screened["results"]}
    for op in switches:
        sig = op["signature"]
        tensors = op.get("tensors") or (_tensors(graphs[sig]) if sig in graphs else None)
        default, knobs = _config(op["baseline"])
        check = audit.get(op["operation"])
        yield dict(
            model=config["model"], input_shape="x".join(map(str, config["shape"])),
            batch_size=config["batch_size"], precision=config["precision"],
            operation=op["operation"], direction=op["direction"], tensors=_compact(tensors) if tensors else "",
            default_engine=default, default_knobs=_compact(knobs),
            candidate_engine=op["engine_id"], candidate_knobs=_compact(op["knobs"]),
            inferred_modules=labels.get(sig, ""), in_challenger="yes" if op["in_challenger"] else "no",
            approved="unvalidated" if approved is None else ("yes" if sig in approved else "no"),
            context_median_change_pct=op["median_time_change_pct"],
            context_wins=op["faster"], context_contrasts=op["comparisons"],
            ablation_median_change_pct=check["median_time_change_pct"] if check else "",
            ablation_wins=check["faster"] if check else "",
            ablation_pairs=len(check["time_changes_pct"]) if check else "", signature=sig,
        )


def finalists(folder, rerank=None):
    """Trace each finalist to all starting points and shortlist entries."""
    manifest = json.loads((folder / "operations.json").read_text())
    screened = json.loads((folder / "screened.json").read_text())
    summary = screened["summary"]
    race = _last_race(folder)
    origins = defaultdict(list)
    origins[()].append("default")
    origins[tuple(range(len(manifest["operations"])))].append("all")
    for name, active in manifest.get("combinations", {}).items():
        if name not in origins[tuple(active)]:
            origins[tuple(active)].append(name)
    for root in manifest.get("roots", []):
        origins[tuple(root["active"])].append("start/" + root["name"])
    for root in summary.get("roots", []):
        for active in root["kept"]:
            origins[tuple(active)].append("beam/" + root["root"])
    for group in summary.get("sparse", []):
        for active in group["kept"]:
            origins[tuple(active)].append(f"sparse/{group['swaps']}")
    times = {tuple(n["active"]): n["step_ms"] for n in race["nodes"]}
    later = {}
    if rerank:
        check = json.loads(rerank.read_text())
        if (check.get("stage") != "rerank" or check["operations"] != manifest["operations"]
                or check["stack"] != screened["stack"] or check["previous_ranked"] != race["ranked"]
                or sorted(check["ranked"]) != sorted(race["ranked"])):
            raise ValueError("Mismatched finalist comparison")
        later = {tuple(n["active"]): n["step_ms"] for n in check["nodes"]}
    rank = 0
    for overall, active in enumerate(race["ranked"], 1):
        key = tuple(active)
        rank += bool(active)
        yield dict(rank_including_default=overall, training_rank=rank if active else "",
                   replacements=len(active), operations=" ".join(map(str, active)),
                   origins="|".join(origins[key]) or "beam", step_ms=times[key],
                   time_change_pct=100 * (times[key] / times[()] - 1),
                   recheck_rank=check["ranked"].index(active) + 1 if later else "",
                   recheck_ms=later.get(key, ""),
                   recheck_change_pct=100 * (later[key] / later[()] - 1) if later else "")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--finalists", action="store_true", help="Export final combinations and their origins")
    parser.add_argument("--rerank", type=Path, help="Include an engine-rerank result in the finalist report")
    args = parser.parse_args(argv)
    if args.rerank and not args.finalists:
        parser.error("--rerank requires --finalists")
    dest = args.output.resolve()
    if dest.parent == args.run_dir.resolve() and dest.suffix in {".json", ".jsonl"}:
        parser.error("Choose a CSV output separate from the run data")
    report = list(finalists(args.run_dir, args.rerank) if args.finalists else rows(args.run_dir))
    if not report:
        parser.error("No operations to report")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    main()
