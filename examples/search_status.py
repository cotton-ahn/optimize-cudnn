"""Read saved progress from one or more tree, forest or sparse runs over SSH.

    python examples/search_status.py runs/unet runs/mobile

This reports completed work on disk, even if a process has exited.
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import math
import time


def status(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    if not (folder / "request.json").exists():
        return "no request yet"
    request = read("request.json")
    if not (folder / "operations.json").exists():
        return "no operation list yet"
    manifest = read("operations.json")
    settings = request["search"]
    n = len(manifest["operations"])
    limit = min(settings.get("forest", {}).get("max_swaps", 0), n)
    counts = Counter()
    trace = folder / "tree.jsonl"
    if trace.exists():
        with trace.open(encoding="utf-8") as history:
            for line in history:
                if not line.endswith("\n"):
                    break
                record = json.loads(line)
                counts[record["stage"]] += 1
                if record["stage"] == "sparse":
                    counts[record["swaps"]] += len(record["nodes"]) - 1
    parts = [f"{n} ops"]
    for size in range(1, limit + 1):
        parts.append(f"k={size} {counts[size]}/{math.comb(n, size)}")
    beams = 0 if request.get("strategy") == "transfer" else len(manifest.get("roots", [None]))
    if beams:
        parts.append(f"branches {counts['branch']}/{beams * settings['passes'] * n}")
    if (folder / "screened.json").exists():
        summary = read("screened.json")["summary"]
        parts.append(f"selected {len(summary['selected'])}")
        if request.get("search_only"):
            parts.append("search complete")
        else:
            done = len(read("pairs.json")) if (folder / "pairs.json").exists() else 0
            parts.append(f"training pairs {done}/{request['workload']['trials']}")
            if (folder / "validated.json").exists():
                parts.append(read("validated.json")["summary"]["status"])
    elif counts["final"]:
        parts.append("final race saved")
    files = [p for p in folder.glob("*.json*") if p.is_file()]
    age = max(0, time.time() - max(p.stat().st_mtime for p in files))
    parts.append(f"last write {age:.0f}s ago")
    return " | ".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for path in parser.parse_args().folders:
        print(path, status(path))
