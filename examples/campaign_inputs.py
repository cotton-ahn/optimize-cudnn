"""Offline experiment plans and verified inputs for the large-model campaign."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import lzma
import math
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import NamedTemporaryFile

from optimize_cudnn.workloads import DEFAULT_SHAPES, validate_shape
from .prepare_history import MATRIX, catalog
from .survey_matrix import _unique


TABLE = Path(__file__).with_name("campaign.json")
SCALE = TABLE.parents[1] / "docs/benchmarks/scale"
TARGET = "9.29.0.40"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)


def sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def builds():
    expected = list(catalog(MATRIX))
    if len(expected) != 46 or expected[-1] != TARGET:
        raise ValueError("The reference 46-build catalog changed. Review the experiment plan.")
    return expected


def require_builds(path):
    manifest = read(path)
    if not isinstance(manifest, dict) or set(manifest) != set(builds()):
        raise ValueError(f"{path} must list exactly the 46 catalog builds")


@dataclass(frozen=True)
class Case:
    label: str
    model: str
    shape: str
    batch: int
    plugin: str | None = None

    @property
    def dims(self):
        return tuple(int(i) for i in self.shape.split("x"))

    def validate(self, suite):
        if not all(isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", x)
                   for x in (self.label, self.model)):
            raise ValueError(f"Bad case name or model in {self!r}")
        if type(self.batch) is not int or self.batch < 1 or not isinstance(self.shape, str) or not re.fullmatch(
                r"[1-9][0-9]*(x[1-9][0-9]*)?", self.shape):
            raise ValueError(f"Bad shape or batch in {self.label}")
        if suite == "sequence":
            if self.model not in ("gpt_small", "vit_tiny", "lstm_small") or self.plugin:
                raise ValueError("Sequence search supports gpt_small, vit_tiny and lstm_small")
            if self.model == "lstm_small":
                if len(self.dims) != 1:
                    raise ValueError("LSTM needs a sequence length")
                return
        elif len(self.dims) != 2:
            raise ValueError("Convolution search requires a 2D shape")
        if self.plugin is not None:
            if not isinstance(self.plugin, str) or not re.fullmatch(r"[a-zA-Z_][\w.]*:[a-zA-Z_]\w*", self.plugin):
                raise ValueError(f"Invalid plugin in {self.label}")
        elif self.model in DEFAULT_SHAPES:
            validate_shape(self.model, self.dims)
        else:
            raise ValueError(f"Provide a plugin for {self.model}")

    def verify_capture(self, path):
        record = read(path)
        expected = dict(model=self.model, shape=list(self.dims), batch_size=self.batch, precision="fp16",
                        policy="default", search=False, seed=1729, plugin=self.plugin, max_vram_fraction=.85)
        if (record["stack"]["cudnn_build"] != TARGET or not record["plans"]
                or any(record["config"].get(k) != v for k, v in expected.items())):
            raise ValueError(f"{path} does not match the requested workload and cuDNN build")

    def options(self, data_dir):
        args = ["--model", self.model, "--shape", self.shape, "--batch-size", str(self.batch),
                "--precision", "fp16", "--data-dir", str(data_dir), "--workers", "2"]
        return args + (["--plugin", self.plugin] if self.plugin else [])


def cases(suite, path=TABLE, labels=None):
    table = read(path)[suite]
    if not isinstance(table, list) or not table:
        raise ValueError("Missing workload list")
    records = {}
    for fields in table:
        if not isinstance(fields, list) or len(fields) not in (4, 5):
            raise ValueError("Each row needs label, model, shape, batch and optional plugin")
        row = Case(*fields)
        row.validate(suite)
        if row.label in records:
            raise ValueError(f"Duplicate case {row.label}")
        records[row.label] = row
    if labels is not None:
        if not labels or len(set(labels)) != len(labels) or set(labels) - set(records):
            raise ValueError("Unknown, empty or duplicate case selection")
        return [records[k] for k in labels]
    return list(records.values())


def describe(suite, workloads):
    spec = dict(suite=suite, cases=[asdict(r) for r in workloads], epochs=3, trials=4, precision="fp16",
                target=TARGET, max_vram_fraction=.85)
    if suite != "sequence":
        spec["required_builds"] = builds()
    if suite == "scale":
        data = read(SCALE / "search.json")["targets"]
        counts = {d["run"]: d["winners"] for d in data}
        if any(c.label not in counts for c in workloads):
            raise ValueError("For new cases use the large suite and capture fresh measurements")
        spec["saved_pool"] = dict(singles=sum(counts[c.label] for c in workloads),
                                  pairs=sum(math.comb(counts[c.label], 2) for c in workloads))
    return spec


def _publish(target, stream, *, replace=False):
    """Copy a single file atomically, never overwriting live timing state."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            shutil.copyfileobj(stream, f, 2**20)
            f.close()
            if target.exists() and not replace:
                if sha(tmp) != sha(target):
                    raise ValueError(f"Existing campaign input was modified: {target}")
            else:
                tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


def unpack_scale(dest, workloads):
    """Extract only explicitly named members from the checksummed reference dataset."""
    checksums = {name: digest for digest, name in
                 (line.split() for line in (SCALE / "SHA256SUMS").read_text().splitlines())}
    for name in ("survey.sqlite3.xz", "operators.tar.xz"):
        if sha(SCALE / name) != checksums[name]:
            raise ValueError(f"Checksum mismatch for {name}")
    database = dest / "survey.sqlite3"
    if not database.exists():
        with lzma.open(SCALE / "survey.sqlite3.xz") as source:
            _publish(database, source)
    with tarfile.open(SCALE / "operators.tar.xz", "r:xz") as archive:
        for case in workloads:
            for file in ("base.json", "final.json", "timing.sqlite3"):
                info = archive.getmember(f"operators/{case.label}/{file}")
                if not info.isfile():
                    raise ValueError(f"Expected file for {info.name}")
                with archive.extractfile(info) as stream:
                    _publish(dest / case.label / file, stream)
            case.verify_capture(dest / case.label / "base.json")
