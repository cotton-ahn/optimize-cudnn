"""Small offline baseline for the question "does a ranking transfer to another model?"

    python examples/evaluate_transfer.py comparisons.jsonl

Use one sparse or forest sweep per model on the same stack. These are
descriptive scores on noisy step timings. No engine is installed or approved.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


def features(added):
    """Permutation-invariant features available before timing the model."""
    values = Counter(swaps=len(added))
    for op in added:
        direction = op["direction"]
        keys = (direction, f"default/{direction}/{op['baseline']['engineId']}",
                f"engine/{direction}/{op['engine_id']}",
                f"knobs/{direction}/{op['engine_id']}/{json.dumps(op['knobs'], sort_keys=True)}")
        values.update(keys)
        for name, dims in op["tensors"].items():
            for axis, dim in enumerate(dims):
                values[f"{name}/{axis}"] += math.log2(dim)
        if op.get("workspace_bytes") is not None:
            values["workspace"] += math.log2(1 + op["workspace_bytes"])
    return values


def evaluate(rows):
    import numpy as np

    groups = defaultdict(list)
    runs = {}
    environment = None
    for item in rows:
        source = item["source"]
        if item["scope"] != "step" or source["stage"] != "sparse":
            continue
        x = item["features"]
        current = (x["stack"], x["precision"], source["warmup"], source["steps"])
        if environment is None:
            environment = current
        if environment != current:
            raise ValueError("Use matching stacks, precision, warmup and step counts")
        group = item["model_group"]
        if runs.setdefault(group, source["run"]) != source["run"]:
            raise ValueError("Use one sparse sweep per model for this example")
        groups[group].append((features(x["added"]), item["target"]["log_speedup"]))
    if len(groups) < 2:
        raise ValueError("Need sparse comparisons from at least two distinct models")

    def matrix(data, columns):
        return np.array([[row[key] for key in columns] for row, _ in data], dtype=float), np.array(
            [y for _, y in data], dtype=float)

    results = []
    for held_out, test in sorted(groups.items()):
        train = [r for key, data in groups.items() if key != held_out for r in data]
        # Fit the entire feature vocabulary, scaling and coefficients on training models only.
        columns = sorted({key for row, _ in train for key in row})
        x, y = matrix(train, columns)
        z, actual = matrix(test, columns)
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale < 1e-8] = 1
        x, z = (x - mean) / scale, (z - mean) / scale
        coefficients = np.linalg.solve(x.T @ x + 0.1 * len(train) * np.eye(len(columns)), x.T @ (y - y.mean()))
        prediction = y.mean() + z @ coefficients
        # Mean and majority sign from training models are the constant baselines.
        results.append(dict(held_out=held_out, train=len(train), test=len(test),
                            mean_abs_log_error=float(np.mean(abs(prediction - actual))),
                            constant_error=float(np.mean(abs(y.mean() - actual))),
                            direction_accuracy=float(np.mean((prediction > 0) == (actual > 0))),
                            constant_accuracy=float(np.mean((np.mean(y > 0) > .5) == (actual > 0))),
                            correlation=float(np.corrcoef(prediction, actual)[0, 1])
                            if prediction.std() > 1e-12 and actual.std() > 1e-12 else None))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparisons", type=Path)
    args = parser.parse_args()
    with args.comparisons.open(encoding="utf-8") as stream:
        print(json.dumps(evaluate(map(json.loads, stream)), indent=2, allow_nan=False))
