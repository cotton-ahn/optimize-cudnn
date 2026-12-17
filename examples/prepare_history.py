"""List or prepare the cuDNN 9 Linux x86-64 CUDA 12 survey overlays.

Running without --download only reads docs/benchmarks/matrix.csv. Downloading
the full snapshot transfers about 31 GB and needs more space for extracted
libraries. Use a private cache. No wheel or supplied interpreter is executed.

Supply existing virtual environments via --python TORCH_VERSION=PATH. The
snapshot uses torch/torchvision 2.6.0/0.21.0 on cu124, 2.7.1/0.22.1 on cu126
and 2.14.1/0.29.1 on cu126. Include the project's benchmark dependencies,
nvidia-cudnn-frontend and nvidia-cuda-nvcc-cu12 matching each CUDA minor.
The survey verifies the actual loaded libraries in a separate step.

    python examples/prepare_history.py
    python examples/prepare_history.py --download --build 9.1.0.70 9.5.1.17 9.29.0.40 \\
        --python 2.6.0=.matrix/history/torch260/bin/python \\
        --python 2.7.1=.matrix/history/torch271/bin/python \\
        --python 2.14.1=.venv/bin/python --output runs/history/runtimes.json

Omit --build to select all builds. Pass the output as --runtimes to
examples/survey_matrix.py. Paths supplied here are relative to the working
directory. The manifest contains absolute paths preserving venv symlinks.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from email.parser import BytesHeaderParser
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from urllib.parse import urlsplit
import zipfile

MATRIX = Path(__file__).resolve().parents[1] / "docs/benchmarks/matrix.csv"
INDEX = "https://pypi.org/pypi/nvidia-cudnn-cu12/json"
LIBRARY = "nvidia/cudnn/lib/libcudnn.so.9"


def catalog(path, builds=()):
    """Use cu124 through cuDNN 9.4 and cu126 from cuDNN 9.5 onwards."""
    result = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            version = row["cudnn"]
            if row["status"] not in {"trained", "not_measured"} or not re.fullmatch(r"9(?:\.\d+){3}", version):
                continue
            if row["cuda"] != ("12.4" if int(version.split(".")[1]) < 5 else "12.6"):
                continue
            if builds and version not in builds:
                continue
            if version in result:
                raise ValueError(f"Ambiguous matrix rows for {version}")
            result[version] = dict(cuda=row["cuda"], torch=row["torch_track"], torchvision=row["torchvision_track"])
    if missing := set(builds) - result.keys():
        raise ValueError(f"Unknown cuDNN builds: {sorted(missing)}")
    if not result:
        raise ValueError("No matching cuDNN builds")
    return dict(sorted(result.items(), key=lambda item: tuple(map(int, item[0].split(".")))))


def _interpreters(options, rows):
    paths = {}
    for arg in options:
        version, _, name = arg.partition("=")
        python = Path(name).expanduser().absolute()
        if not version or version in paths or not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"Expected a unique --python TORCH_VERSION=EXECUTABLE, got {arg!r}")
        paths[version] = python
    if missing := {row["torch"] for row in rows.values()} - paths.keys():
        raise ValueError(f"Missing --python mappings for {sorted(missing)}")
    return paths


def _wheel(releases, build):
    pattern = rf"nvidia_cudnn_cu12-{re.escape(build)}-py3-none-manylinux[0-9_]+_x86_64\.whl"
    matches = [w for w in releases.get(build, []) if not w.get("yanked") and re.fullmatch(pattern, w["filename"])]
    if len(matches) != 1:
        raise ValueError(f"Expected one non-yanked x86-64 manylinux wheel for {build}")
    wheel, = matches
    url = urlsplit(wheel["url"])
    digest = wheel["digests"]["sha256"]
    if (url.scheme != "https" or url.netloc != "files.pythonhosted.org"
            or not url.path.endswith("/" + wheel["filename"]) or not re.fullmatch("[0-9a-f]{64}", digest)
            or type(wheel["size"]) is not int or wheel["size"] <= 0):
        raise ValueError(f"Invalid PyPI wheel metadata for {build}")
    return dict(url=wheel["url"], size=wheel["size"], sha256=digest)


def _digest(stream, output=None, limit=None):
    digest = hashlib.sha256()
    length = 0
    while block := stream.read(1 << 20):
        length += len(block)
        if limit is not None and length > limit:
            raise ValueError("Wheel exceeds the published size")
        digest.update(block)
        if output is not None:
            output.write(block)
    return length, digest.hexdigest()


def _extract(wheel, target, build):
    # Only data needed by the interposer, loader and distribution lookup.
    # Never extract Python, .pth files, scripts or archive-supplied symlinks.
    info = f"nvidia_cudnn_cu12-{build}.dist-info/"
    files = {}
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            name = member.filename
            if not (re.fullmatch(r"nvidia/cudnn/lib/libcudnn[a-z0-9_]*\.so\.9", name)
                    or re.fullmatch(r"nvidia/cudnn/include/[a-zA-Z0-9_]+\.h", name)
                    or name in {info + tag for tag in ("METADATA", "LICENSE", "WHEEL")}):
                continue
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, destination.open("xb") as dst:
                size, files[name] = _digest(src, dst)
                if name == LIBRARY and not size:
                    raise ValueError(f"Empty cuDNN library in {build}")
    if LIBRARY not in files or info + "METADATA" not in files:
        raise ValueError(f"Missing cuDNN library or distribution metadata in {build}")
    with (target / info / "METADATA").open("rb") as stream:
        meta = BytesHeaderParser().parse(stream)
    if meta.get("Name", "").lower().replace("_", "-") != "nvidia-cudnn-cu12" or meta.get("Version") != build:
        raise ValueError(f"Mismatched cuDNN distribution metadata for {build}")
    return files


def _verify_cache(dest, wheel):
    marker = json.loads((dest / "ready.json").read_text())
    actual = {path.relative_to(dest).as_posix() for path in dest.rglob("*") if path.is_file()}
    if (marker["wheel"] != wheel or LIBRARY not in marker["files"]
            or actual != set(marker["files"]) | {"ready.json"}
            or dest.is_symlink() or any(p.is_symlink() for p in dest.rglob("*"))):
        raise ValueError(f"Unverified overlay in {dest}. Use a fresh cache directory.")
    for name, expected in marker["files"].items():
        with (dest / name).open("rb") as stream:
            if _digest(stream)[1] != expected:
                raise ValueError(f"Cached file failed verification: {dest / name}")


def _prepare(root, build, wheel):
    dest = root / build
    if dest.exists():
        _verify_cache(dest, wheel)
        return dest
    with TemporaryDirectory(dir=root) as tmp:
        archive, target = Path(tmp) / "wheel.whl", Path(tmp) / "overlay"
        with urlopen(wheel["url"], timeout=120) as src, archive.open("wb") as dst:
            size, digest = _digest(src, dst, wheel["size"])
        if (size, digest) != (wheel["size"], wheel["sha256"]):
            raise ValueError(f"Size or SHA-256 mismatch for {build}")
        files = _extract(archive, target, build)
        (target / "ready.json").write_text(json.dumps(dict(wheel=wheel, files=files), indent=2) + "\n")
        # A concurrent invocation may already have published a complete copy.
        try:
            target.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
            _verify_cache(dest, wheel)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--build", action="extend", nargs="+", default=[])
    parser.add_argument("--download", action="store_true", help="Fetch and verify wheel overlays and write the manifest")
    parser.add_argument("--python", metavar="TORCH_VERSION=PATH", action="append", default=[])
    parser.add_argument("--cache-dir", type=Path, default=Path(".matrix/history/overlays"))
    parser.add_argument("--output", type=Path, default=Path("runs/history/runtimes.json"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        rows = catalog(args.matrix, args.build)
        if not args.download:
            print(json.dumps(rows, indent=2))
            return 0
        paths = _interpreters(args.python, rows)
        root = args.cache_dir.resolve()
        output = args.output.absolute()
        if args.jobs < 1:
            raise ValueError("Use at least one download worker")
        if (output.resolve() in {args.matrix.resolve(), *(p.resolve() for p in paths.values())}
                or any(output.resolve().is_relative_to(root / build) for build in rows)):
            raise ValueError("Manifest path conflicts with an input or wheel overlay")
        with urlopen(INDEX, timeout=60) as stream:
            releases = json.load(stream)["releases"]
        wheels = {v: _wheel(releases, v) for v in rows}
        root.mkdir(parents=True, exist_ok=True)

        def prepare(build):
            overlay = _prepare(root, build, wheels[build])
            print(f"{build} verified", file=sys.stderr, flush=True)
            return dict(python=str(paths[rows[build]["torch"]]), overlay=str(overlay))

        with ThreadPoolExecutor(max_workers=args.jobs) as workers:
            manifest = dict(zip(rows, workers.map(prepare, rows)))
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            staged = Path(tmp) / "runtimes.json"
            staged.write_text(json.dumps(manifest, indent=2) + "\n")
            staged.replace(output)
        print(f"Wrote {len(rows)} runtimes to {output}")
        return 0
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
