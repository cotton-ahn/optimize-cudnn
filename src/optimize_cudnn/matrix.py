"""Plan and run isolated PyTorch and cuDNN training benchmarks on Linux."""

from __future__ import annotations

import ctypes
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from email.parser import BytesParser
from hashlib import sha256
from html.parser import HTMLParser
from importlib.metadata import distributions
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import unquote, urldefrag, urljoin, urlsplit
from urllib.request import Request, urlopen

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version


# Exact native pins from published PyTorch Linux x86_64 wheel metadata.
# https://pytorch.org/get-started/previous-versions/
# https://github.com/pytorch/pytorch/blob/main/RELEASE.md
_TRACKS = {
    "11.8": ("2.7.1", "0.22.1", "9.1.0.70"),
    "12.1": ("2.5.1", "0.20.1", "9.1.0.70"),
    "12.4": ("2.6.0", "0.21.0", "9.1.0.70"),
    "12.6": ("2.14.1", "0.29.1", "9.10.2.21"),
    "12.8": ("2.11.0", "0.26.0", "9.19.0.56"),
    "12.9": ("2.13.0", "0.28.0", "9.20.0.48"),
    "13.0": ("2.14.1", "0.29.1", "9.24.0.43"),
    "13.2": ("2.16.0", "0.29.2", "9.28.1.4"),
    "13.4": ("2.16.0", "0.29.2", "9.28.1.4"),
}
# Newest older wheel for each distinct ABI floor, in descending Torch order.
_OLDER_TRACKS = {
    "12.6": (("2.7.1", "0.22.1", "9.5.1.17"),),
    "12.8": (("2.10.0", "0.25.0", "9.10.2.21"), ("2.7.1", "0.22.1", "9.7.1.26")),
    "12.9": (("2.11.0", "0.26.0", "9.17.1.4"), ("2.10.0", "0.25.0", "9.10.2.21")),
    "13.0": (("2.13.0", "0.28.0", "9.20.0.48"), ("2.11.0", "0.26.0", "9.19.0.56"),
             ("2.10.0", "0.25.0", "9.15.1.9"), ("2.9.1", "0.24.1", "9.13.0.50")),
    "13.2": (("2.15.0", "0.29.2", "9.26.0.51"), ("2.14.1", "0.29.2", "9.24.0.43"),
             ("2.13.0", "0.28.0", "9.20.0.48")),
    "13.4": (("2.15.0", "0.29.2", "9.26.0.51"),),
}
_RELEASES = {
    "11": ("9.6.0.74", "9.10.2.21"),
    "12": ("9.10.2.21", "9.26.1.1", "9.27.0.42", "9.28.1.4", "9.29.0.40"),
    "13": ("9.24.0.43", "9.26.1.1", "9.27.0.42", "9.28.1.4", "9.29.0.40"),
}


@dataclass(frozen=True)
class MatrixCell:
    cuda: str
    torch: str
    torchvision: str
    torch_index: str
    cudnn_package: str
    bundled_cudnn: str
    cudnn: str
    source: str
    status: str = "candidate"
    reason: str | None = None
    min_driver: str | None = None
    wheel: str | None = None
    source_python: str | None = None
    runtime_root: str | None = None

    @property
    def expected_cudnn(self) -> str:
        return self.bundled_cudnn if self.cudnn == "bundled" else self.cudnn


def _channel(cuda: str) -> str:
    if not re.fullmatch(r"\d{2}\.\d", cuda):
        raise ValueError(f"Invalid CUDA version {cuda!r}. Use a version such as 12.6.")
    return "cu" + cuda.replace(".", "")


def _family(cuda: str) -> str:
    return cuda.split(".")[0]


def _index(cuda: str) -> str:
    return f"https://download.pytorch.org/whl/{_channel(cuda)}"


def _driver_floor(cuda: str, cudnn: str) -> str | None:
    # https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html
    # https://docs.nvidia.com/deeplearning/cudnn/backend/v9.26.0/reference/support-matrix.html
    if _family(cuda) == "13":
        return "615.71.09" if Version(cudnn) >= Version("9.26.0") else "580.65.06"
    return {"11": "450.80.02", "12": "525.60.13"}.get(_family(cuda))


def _release(version: str) -> tuple[int, ...]:
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+(?:\.\d+)?", version):
        raise ValueError(f"Invalid cuDNN release {version!r}. Use a full release or 'bundled'.")
    return Version(version).release


def _abi_compatible(runtime: str, compiled: str) -> bool:
    candidate, baseline = _release(runtime), _release(compiled)
    return candidate[0] == baseline[0] and candidate[1] >= baseline[1]


def _cell(track: dict, release: str, source: str, wheel: str | None = None) -> MatrixCell:
    cuda = track["cuda"]
    bundled = str(track["bundled_cudnn"])
    requested = bundled if release == "bundled" else release
    reason = None
    if not _abi_compatible(requested, bundled):
        reason = f"cuDNN {requested} is outside or below the PyTorch build's cuDNN {bundled} ABI."
    return MatrixCell(
        cuda=cuda, torch=str(track["torch"]), torchvision=str(track["torchvision"]),
        torch_index=track.get("torch_index", _index(cuda)).rstrip("/"),
        cudnn_package=track.get("cudnn_package", f"nvidia-cudnn-cu{_family(cuda)}"),
        bundled_cudnn=bundled, cudnn=release, source=source,
        status="unavailable" if reason else "candidate", reason=reason,
        min_driver=track.get("min_driver", _driver_floor(cuda, requested)), wheel=wheel,
        source_python=track.get("python"), runtime_root=track.get("runtime_roots", {}).get(requested),
    )


class _WheelLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        fields = dict(attrs)
        if tag == "a" and fields.get("href") and "data-yanked" not in fields:
            self.links.append((fields["href"], fields.get("data-requires-python")))


def _fetch(url: str, accept: str = "*/*") -> bytes:
    request = Request(url, headers={"User-Agent": "optimize-cudnn matrix", "Accept": accept})
    with urlopen(request, timeout=20) as response:
        return response.read()


def _wheel_version(filename: str, python: str | None, tags: set) -> Version | None:
    try:
        _, version, _, wheel_tags = parse_wheel_filename(filename)
    except InvalidWheelFilename:
        return None
    if not tags.intersection(wheel_tags) or version.is_prerelease:
        return None
    if python and not SpecifierSet(python).contains(".".join(map(str, sys.version_info[:3]))):
        return None
    return version


def _discover_cuda() -> list[str]:
    # Read the published channels each time. New CUDA channels can precede a
    # matching torchvision wheel, in which case the plan records the gap.
    page = _WheelLinks()
    page.feed(_fetch("https://download.pytorch.org/whl/").decode())
    channels = set(_TRACKS)
    for link, _ in page.links:
        match = re.fullmatch(r"cu(\d{2})(\d)/?", link)
        if match and int("".join(match.groups())) >= 118:
            channels.add(".".join(match.groups()))
    return sorted(channels, key=Version)


def _torch_wheels(cuda: str, project: str, tags: set) -> dict[Version, str]:
    url = f"{_index(cuda)}/{project}/"
    page = _WheelLinks()
    try:
        page.feed(_fetch(url).decode())
    except HTTPError as exc:
        if exc.code in (403, 404):
            return {}
        raise
    wheels = {}
    for link, python in page.links:
        wheel = urljoin(url, link)
        filename = unquote(urlsplit(wheel).path.rsplit("/", 1)[-1])
        version = _wheel_version(filename, python, tags)
        if version and version.local == _channel(cuda):
            wheels.setdefault(Version(version.public), wheel)
    return wheels


def _wheel_requirement(wheel: str, package: str) -> Requirement | None:
    try:
        metadata = BytesParser().parsebytes(_fetch(urldefrag(wheel).url + ".metadata"))
    except HTTPError as exc:
        if exc.code in (403, 404):
            return None
        raise
    for value in metadata.get_all("Requires-Dist", ()):
        dependency = Requirement(value)
        if canonicalize_name(dependency.name) != package or (dependency.marker and not dependency.marker.evaluate()):
            continue
        return dependency
    return None


def _torch_pin(wheel: str, package: str) -> str | None:
    dependency = _wheel_requirement(wheel, package)
    if dependency:
        for specifier in dependency.specifier:
            if specifier.operator == "==" and "*" not in specifier.version:
                return specifier.version
    return None


def _discover_torch_tracks(cuda: str, tags: set) -> list[dict]:
    torch_wheels = _torch_wheels(cuda, "torch", tags)
    vision_wheels = _torch_wheels(cuda, "torchvision", tags)
    package = f"nvidia-cudnn-cu{_family(cuda)}"
    visions = {vision: _wheel_requirement(wheel, "torch")
               for vision, wheel in sorted(vision_wheels.items(), reverse=True)}
    tracks = []
    for version in sorted(torch_wheels, reverse=True):
        if version < Version("2.5"):
            continue
        # Modern torchvision wheels may support multiple Torch minor releases.
        # Use a snapshot fallback only if an old wheel lacks online metadata.
        build = Version(f"{version}+{_channel(cuda)}")
        vision = next((candidate for candidate, requirement in visions.items()
                       if requirement and requirement.specifier and build in requirement.specifier), None)
        if vision is None and cuda in _TRACKS and str(version) == _TRACKS[cuda][0]:
            fallback = Version(_TRACKS[cuda][1])
            if fallback in visions and visions[fallback] is None:
                vision = fallback
        if vision is None:
            continue
        bundled = _torch_pin(torch_wheels[version], package)
        if bundled is None and cuda in _TRACKS and str(version) == _TRACKS[cuda][0]:
            bundled = _TRACKS[cuda][2]
        if bundled:
            tracks.append({"cuda": cuda, "torch": str(version), "torchvision": str(vision),
                           "bundled_cudnn": bundled})
    return tracks


def _discover_cudnn(package: str, tags: set) -> dict[str, str]:
    try:
        data = json.loads(_fetch(f"https://pypi.org/simple/{package}/", "application/vnd.pypi.simple.v1+json"))
    except HTTPError as exc:
        if exc.code == 404:
            return {}
        raise
    wheels = {}
    for item in data["files"]:
        if item.get("yanked"):
            continue
        version = _wheel_version(item["filename"], item.get("requires-python"), tags)
        if version:
            wheels[str(version)] = f"{item['url']}#sha256={item['hashes']['sha256']}"
    return dict(sorted(wheels.items(), key=lambda item: Version(item[0])))


def _discovered_cells(cuda: str, tracks: list[dict], wheels: dict[str, str],
                      releases: list[str] | None) -> list[MatrixCell]:
    tracks = sorted(tracks, key=lambda item: Version(item["torch"]), reverse=True)
    requests = list(dict.fromkeys(releases or ["bundled", *wheels]))
    if not tracks:
        absent = {"cuda": cuda, "torch": "0.0.0", "torchvision": "0.0.0", "bundled_cudnn": "0.0.0"}
        return [replace(_cell(absent, release, "public_wheels", wheels.get(release)), status="unavailable",
                        reason="No matching Torch >= 2.5 and torchvision wheels with a cuDNN pin for this Python/platform.")
                for release in requests]
    cells = []
    for release in requests:
        if release == tracks[0]["bundled_cudnn"] and "bundled" in requests:
            continue
        if release == "bundled":
            cells.append(_cell(tracks[0], release, "public_wheels"))
            continue
        matching = next((track for track in tracks if _abi_compatible(release, track["bundled_cudnn"])), None)
        cell = _cell(matching or tracks[0], release, "public_wheels", wheels.get(release))
        if release not in wheels:
            cell = replace(cell, status="unavailable", reason="No stable cuDNN wheel for this Python/platform.")
        elif matching is None:
            cell = replace(cell, status="unavailable", reason="No matched Torch wheel declares a compatible cuDNN ABI.")
        cells.append(cell)
    return cells


def build_matrix(catalog: Path | None = None, *, cuda: list[str] | None = None,
                 cudnn: list[str] | None = None, discover: bool = False) -> list[MatrixCell]:
    """Select matched Torch/vision wheels and stable cuDNN runtime candidates."""
    if catalog and discover:
        raise ValueError("Use a custom catalog for exact Torch tracks or discovery for public wheels.")
    for version in cudnn or []:
        if version != "bundled":
            _release(version)
    selected = list(dict.fromkeys(cuda or _TRACKS))
    for version in selected:
        _channel(version)
    if discover:
        tags = set(sys_tags())
        try:
            if not cuda:
                selected = _discover_cuda()
            families = list(dict.fromkeys(_family(version) for version in selected))
            with ThreadPoolExecutor(max_workers=4) as executor:
                tracks = {version: executor.submit(_discover_torch_tracks, version, tags) for version in selected}
                wheels = {v: executor.submit(_discover_cudnn, f"nvidia-cudnn-cu{v}", tags) for v in families}
                return [cell for v in selected for cell in
                        _discovered_cells(v, tracks[v].result(), wheels[_family(v)].result(), cudnn)]
        except OSError as exc:
            raise ValueError(f"Public wheel discovery failed: {exc}") from exc
    if catalog:
        tracks = json.loads(Path(catalog).read_text())["tracks"]
    else:
        unknown = set(selected) - _TRACKS.keys()
        if unknown:
            raise ValueError(f"Unknown CUDA tracks {', '.join(sorted(unknown))}. Use discovery or a custom catalog.")
        tracks = [{"cuda": v, "torch": _TRACKS[v][0], "torchvision": _TRACKS[v][1],
                   "bundled_cudnn": _TRACKS[v][2]} for v in selected]
    cells = []
    for track in tracks:
        version = track["cuda"]
        if cuda and version not in cuda:
            continue
        defaults = ["bundled", *(v for v in _RELEASES.get(_family(version), ()) if v != track["bundled_cudnn"])]
        releases = dict.fromkeys(cudnn or track.get("cudnn", defaults))
        for release in releases:
            if release == track["bundled_cudnn"] and "bundled" in releases:
                continue
            selected_track = track
            if not catalog and release != "bundled" and not _abi_compatible(release, track["bundled_cudnn"]):
                for torch, vision, pin in _OLDER_TRACKS.get(version, ()):
                    if _abi_compatible(release, pin):
                        selected_track = dict(track, torch=torch, torchvision=vision, bundled_cudnn=pin)
                        break
            cells.append(_cell(selected_track, release, "catalog" if catalog else "snapshot"))
    if not cells:
        raise ValueError("No matrix cells match the selected tracks.")
    return cells


def _environment() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "VIRTUAL_ENV",
                "PYTORCH_SKIP_CUDNN_COMPATIBILITY_CHECK", "CONDA_PREFIX", "OPTIMIZE_CUDNN_PROFILE",
                "OPTIMIZE_CUDNN_RUNTIME_ROOT", "OPTIMIZE_CUDNN_RUNTIME_BUILD",
                "PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PIP_ROOT", "PYTHONUSERBASE"):
        env.pop(key, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run(command: list[str], env: dict, log: Path) -> None:
    with log.open("ab") as stream:
        result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Subprocess exited {result.returncode}. See {log}.")


def _json_write(path: Path, data: dict | list) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _key(*parts: str) -> str:
    return sha256(json.dumps(parts).encode()).hexdigest()[:20]


def _tool_revision() -> str:
    root = Path(__file__).parent
    digest = sha256()
    for source in sorted([*root.rglob("*.py"), *root.rglob("*.cpp")]):
        digest.update(str(source.relative_to(root)).encode() + b"\0")
        digest.update(sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def _cached_path(record: dict, key: str, base: Path, *, executable: bool = False) -> bool:
    value = record.get(key)
    if not isinstance(value, str):
        return False
    path = Path(value)
    # A venv interpreter itself may be a symlink to the system Python.
    if executable:
        return path.parent.resolve().is_relative_to(base) and path.is_file() and os.access(path, os.X_OK)
    return path.resolve().is_relative_to(base) and path.exists()


def _read_marker(marker: Path) -> dict:
    try:
        data = json.loads(marker.read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _has_cudnn(root: Path) -> bool:
    return any(path.is_file() for path in (root / "nvidia/cudnn/lib").glob("libcudnn.so.*"))


def _prepare_track(cell: MatrixCell, directory: Path, package: str, env: dict, log: Path,
                   offline: bool, revision: str, native_headers: bool = False) -> dict:
    import fcntl

    key = _key(sys.executable, sys.version, cell.cuda, cell.torch, cell.torchvision, cell.torch_index,
               cell.cudnn_package, cell.bundled_cudnn, cell.source_python or "", package, revision, str(native_headers))
    track = directory / f"torch-{cell.cuda}-{key}"
    track.mkdir(parents=True, exist_ok=True)
    marker = track / "ready.json"
    with (track / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        copy_tool = bool(cell.source_python or package == "optimize-cudnn")
        cached = _read_marker(marker)
        if (_cached_path(cached, "python", track, executable=True)
                and all(_cached_path(cached, key, track) for key in ("site", "bundled", "requirements"))
                and (not copy_tool or _cached_path(cached, "tool", track))
                and _has_cudnn(Path(cached["bundled"]))):
            return cached
        if offline and not cell.source_python:
            raise RuntimeError(f"Offline mode requires a prepared Torch environment at {track}.")
        attempt = Path(tempfile.mkdtemp(prefix="install-", dir=track))
        venv = attempt / "venv"
        python = str(venv / "bin" / "python")
        if cell.source_python:
            command = "import sys; print(sys.prefix if sys.prefix != sys.base_prefix else '')"
            source = subprocess.check_output([cell.source_python, "-c", command], env=env, text=True).strip()
            if not source:
                raise ValueError("Catalog python must point to a virtual environment.")
            source = str(Path(source).resolve(strict=True))
            if venv.is_relative_to(Path(source)):
                raise ValueError("Matrix environment directory must be outside the source virtual environment.")
            _run(["cp", "-RP", "--reflink=auto", "--", source, str(venv)], env, log)
            _detach_external_site(python, venv, cell.cudnn_package, env, log)
        else:
            _run([sys.executable, "-m", "venv", str(venv)], env, log)
            pip = [python, "-m", "pip", "--disable-pip-version-check", "install"]
            suffix = f"+{_channel(cell.cuda)}" if cell.source in {"public_wheels", "snapshot"} else ""
            _run([*pip, "--index-url", cell.torch_index, "--only-binary=torch,torchvision",
                  f"torch=={cell.torch}{suffix}", f"torchvision=={cell.torchvision}{suffix}"], env, log)
            _run([*pip, "--", "packaging>=24" if copy_tool else package], env, log)
            if native_headers:
                # Linux CUDA 12 runtime wheels omit crt/host_defines.h.
                _run([*pip, "--no-deps", "--", f"nvidia-cuda-nvcc-cu12=={cell.cuda}.*"], env, log)
        if copy_tool:
            # Copy only this package. An entire host site-packages directory on
            # PYTHONPATH would override the chosen Torch and CUDA dependencies.
            shutil.copytree(Path(__file__).parent, attempt / "tool/optimize_cudnn",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        query = (
            "from importlib.metadata import distribution; import json,sys; "
            "dist=distribution(sys.argv[1]); "
            "metadata=next(f for f in dist.files if f.name=='METADATA' and f.parent.suffix=='.dist-info'); "
            "print(json.dumps({'path':str(dist.locate_file('')), 'version':dist.version, "
            "'metadata':str(dist.locate_file(metadata).parent)}))"
        )
        metadata = subprocess.run([python, "-c", query, cell.cudnn_package], env=env,
                                  capture_output=True, text=True, check=False)
        if metadata.returncode:
            raise RuntimeError(f"The Torch environment did not install {cell.cudnn_package}.")
        installed = json.loads(metadata.stdout)
        if installed["version"] != cell.bundled_cudnn:
            raise RuntimeError(f"Torch installed cuDNN {installed['version']}, expected {cell.bundled_cudnn}.")
        site = Path(installed["path"]).resolve()
        source_libraries = site / "nvidia/cudnn"
        dist_info = Path(installed["metadata"]).resolve()
        if (not source_libraries.resolve().is_relative_to(venv.resolve()) or source_libraries.is_symlink()
                or dist_info.parent != site or not dist_info.is_relative_to(venv.resolve())
                or not dist_info.name.endswith(".dist-info")):
            raise RuntimeError("Torch is using a cuDNN installation outside the isolated virtual environment.")
        bundled = attempt / "bundled"
        (bundled / "nvidia").mkdir(parents=True)
        # Put all cuDNN variants outside the Torch wheel's RPATH so its optional
        # libraries cannot come from a different cuDNN distribution.
        freeze = subprocess.check_output([python, "-m", "pip", "freeze"], env=env, text=True)
        requirements = attempt / "requirements.txt"
        requirements.write_text(freeze)
        source_libraries.rename(bundled / "nvidia/cudnn")
        dist_info.rename(bundled / dist_info.name)
        record = {"python": python, "site": str(site), "bundled": str(bundled),
                  "requirements": str(requirements)}
        if copy_tool:
            record["tool"] = str(attempt / "tool")
        _json_write(marker, record)
        return record


def _detach_external_site(python: str, venv: Path, package: str, env: dict, log: Path) -> None:
    query = (
        "from importlib.metadata import distribution; import json,sys,sysconfig; "
        "print(json.dumps([str(distribution(sys.argv[1]).locate_file('')),sysconfig.get_path('purelib')]))"
    )
    paths = subprocess.check_output([python, "-c", query, package], env=env, text=True)
    external, site = (Path(path).resolve() for path in json.loads(paths))
    if external.is_relative_to(venv):
        return
    if not site.is_relative_to(venv):
        raise RuntimeError("The copied Python environment did not resolve to its isolated site-packages directory.")
    _run(["cp", "-RPn", "--reflink=auto", "--", str(external) + "/.", str(site)], env, log)
    for link in site.glob("*.pth"):
        lines = link.read_text().splitlines(keepends=True)
        direct = [line for line in lines if line.strip() and not line.startswith(("#", "import "))]
        if any((site / line.strip()).resolve() == external for line in direct):
            if link.is_symlink():
                link.unlink()
            link.write_text("".join(line for line in lines if line not in direct
                                    or (site / line.strip()).resolve() != external))


def _prepare_runtime(cell: MatrixCell, track: dict, directory: Path, env: dict,
                     log: Path, offline: bool) -> Path:
    import fcntl

    if cell.runtime_root:
        root = Path(cell.runtime_root).resolve()
        if not _has_cudnn(root):
            raise ValueError(f"Catalog runtime root must contain nvidia/cudnn/lib: {root}.")
        return root
    if cell.expected_cudnn == cell.bundled_cudnn:
        return Path(track["bundled"])
    key = _key(sys.version, cell.cudnn_package, cell.cudnn, cell.wheel or "")
    runtime = directory / f"cudnn-{key}"
    runtime.mkdir(parents=True, exist_ok=True)
    marker = runtime / "ready.json"
    with (runtime / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = _read_marker(marker)
        if _cached_path(cached, "root", runtime) and _has_cudnn(Path(cached["root"])):
            return Path(cached["root"])
        if offline:
            raise RuntimeError(f"Offline mode requires a prepared cuDNN wheel at {runtime}.")
        root = Path(tempfile.mkdtemp(prefix="wheel-", dir=runtime))
        requirement = cell.wheel or f"{cell.cudnn_package}=={cell.cudnn}"
        _run([track["python"], "-m", "pip", "--disable-pip-version-check", "install", "--no-deps",
              "--only-binary=:all:", "--target", str(root), "--", requirement], env, log)
        if not _has_cudnn(root):
            raise RuntimeError(f"Selected wheel has no Linux cuDNN shared libraries in {root}.")
        _json_write(marker, {"root": str(root)})
        return root


def _active_driver(env: dict) -> str | None:
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                env=env, capture_output=True, check=False, text=True)
    except FileNotFoundError:
        return None
    for line in result.stdout.splitlines():
        try:
            Version(line.strip())
        except InvalidVersion:
            continue
        return line.strip()
    return None


def _evidence_digest(files: list[Path], launch: dict, requirements: Path) -> str:
    digest = sha256(json.dumps(launch, sort_keys=True).encode())
    for path in [requirements, *files]:
        digest.update(path.name.encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _resume_rows(path: Path, planned: list[dict]) -> list[dict]:
    previous = path.read_bytes()
    rows = json.loads(previous)
    if not isinstance(rows, list) or not rows or len(rows) > len(planned):
        raise ValueError("The resume manifest must contain a nonempty prefix of the requested matrix.")
    for row, expected in zip(rows, planned):
        if not isinstance(row, dict):
            raise ValueError("Malformed matrix row.")
        for key, value in expected.items():
            if key in ("status", "reason"):
                continue
            if key not in row or row[key] != value:
                raise ValueError(f"Cannot resume matrix cell {expected['cell']}. Mismatched {key}.")
    # Keep byte-for-byte evidence outside the benchmark JSON file glob.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="manifest-", suffix=".previous", delete=False) as stream:
        stream.write(previous)
    return rows


def _reusable_cell(row: dict, cell: MatrixCell, run_dir: Path, directory: Path, suite: bool) -> bool:
    """A completed row can be reused only while its artifacts and launcher survive."""
    if row.get("status") != "complete":
        return False
    try:
        result = Path(row["result"]).resolve(strict=True)
        if (result.parent.parent != run_dir or result.name != ("benchmarks" if suite else "benchmark.json")
                or not re.fullmatch(rf"{row['cell']}(?:-attempt-\d+)?", result.parent.name)):
            return False
        files = sorted(result.glob("*.json")) if suite else [result]
        if not files or any(p.is_symlink() or not p.is_file() for p in files):
            return False
        launch = row["launch"]
        libraries = Path(launch["cudnn_library_dir"]).resolve(strict=True)
        root = Path(launch["python_paths"][0]).resolve(strict=True)
        requirements = Path(row["requirements"])
        if (not _cached_path(launch, "python", directory, executable=True)
                or not _cached_path(row, "requirements", directory)
                or launch["cudnn_build"] != cell.expected_cudnn
                or not _has_cudnn(root) or libraries != root / "nvidia/cudnn/lib"
                or Path(launch["library_paths"][0]).resolve() != libraries
                or not all(Path(p).is_dir() for p in [*launch["python_paths"], *launch["library_paths"]])
                or row["evidence_sha256"] != _evidence_digest(files, launch, requirements)):
            return False
        observed = row["observed"]
        if (observed != json.loads((result.parent / "runtime.json").read_text())
                or observed["verification"] != "verified" or observed["cuda"] != cell.cuda
                or observed["cudnn"] != cell.expected_cudnn
                or Version(observed["torch"]).public != Version(cell.torch).public
                or Version(observed["torchvision"]).public != Version(cell.torchvision).public
                or not all(Path(p).is_file() for p in [*observed["cudnn_paths"], *observed["cuda_runtimes"]])):
            return False
        counts = _verify_results(files, cell, libraries)
        return bool(counts.get("ok")) and counts == row["benchmark_statuses"]
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError):
        return False


def _attempt_path(run_dir: Path, ordinal: int, retry: bool) -> Path:
    target = run_dir / str(ordinal)
    attempt = 1
    while retry or target.exists() or target.is_symlink():
        retry = False
        attempt += 1
        target = run_dir / f"{ordinal}-attempt-{attempt}"
    return target


def run_matrix(cells: list[MatrixCell], *, output_dir: Path, environment_dir: Path, package: str,
               benchmark_args: list[str], offline: bool = False, suite: bool = False,
               resume: Path | None = None) -> list[dict]:
    """Run a new matrix or resume a matching manifest, retaining every attempt."""
    if not sys.platform.startswith("linux"):
        raise ValueError("The isolated matrix runner requires Linux.")
    import fcntl

    output_option = "--output-dir" if suite else "--output"
    if any(arg == output_option or arg.startswith(output_option + "=") for arg in benchmark_args):
        raise ValueError("The matrix runner sets the benchmark output path per cell.")
    output_dir = Path(output_dir).resolve()
    directory = Path(environment_dir).resolve()
    if resume is None:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(prefix="matrix-", dir=output_dir)) / "manifest.json"
    else:
        path = Path(resume).resolve(strict=True)
        if path.name != "manifest.json" or path.parent.parent != output_dir:
            raise ValueError("Use the original matrix manifest.json and its original --output-dir.")
    run_dir = path.parent
    env = _environment()
    driver = _active_driver(env)
    revision = _tool_revision()
    plan = [asdict(cell) for cell in cells]
    selection = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    settings = {k: env.get(k) for k in (
        "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
        "TORCH_CUDNN_V8_API_DISABLED", "TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "CUDNN_CONV_WSCAP_DBG",
    )}
    software = _key(sys.executable, sys.version, os.uname().nodename, str(Path.cwd()), str(directory),
                    str(package), json.dumps(settings, sort_keys=True))
    for ordinal, row in enumerate(plan, 1):
        row.update(cell=ordinal, driver=driver, manifest=str(path), tool_revision=revision,
                   software=software, selection_sha256=selection, benchmark_args=benchmark_args, suite=suite)
    with (run_dir / ".matrix.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Matrix run is already active at {run_dir}.") from exc
        previous = _resume_rows(path, plan) if resume is not None else []
        directory.mkdir(parents=True, exist_ok=True)
        # Preserve the later rows even when an earlier retry gets interrupted.
        manifest = [*previous, *plan[len(previous):]]
        for index, cell in enumerate(cells):
            row = plan[index]
            if cell.status != "candidate":
                manifest[index] = row
                continue
            retry = index < len(previous) and previous[index].get("status") != "candidate"
            if retry and _reusable_cell(previous[index], cell, run_dir, directory, suite):
                continue
            target = _attempt_path(run_dir, index + 1, retry)
            row.update(status="running", attempt_dir=str(target))
            manifest[index] = row
            _json_write(path, manifest)
            _run_cell(cell, row, target, directory, package, env, benchmark_args, offline, revision, suite)
            _json_write(path, manifest)
        _json_write(path, manifest)
    return manifest


def _run_cell(cell: MatrixCell, row: dict, cell_dir: Path, directory: Path, package: str, env: dict,
              args: list[str], offline: bool, revision: str, suite: bool) -> None:
    if row["driver"] and cell.min_driver and Version(row["driver"]) < Version(cell.min_driver):
        row.update(status="unsupported_driver", reason=f"NVIDIA documents driver >= {cell.min_driver} for this cell.")
        return
    cell_dir.mkdir()
    log = cell_dir / "run.log"
    row["log"] = str(log)
    try:
        headers = (not cell.source_python and _family(cell.cuda) == "12" and
                   ("--engine-trace" in args or any("heuristic-" in arg for arg in args)))
        track = _prepare_track(cell, directory, package, env, log, offline, revision, native_headers=headers)
        root = _prepare_runtime(cell, track, directory, env, log, offline)
        libraries = root / "nvidia/cudnn/lib"
        site = Path(track["site"])
        dependencies = sorted(path for path in (site / "nvidia").glob("*/lib") if path.is_dir())
        python_paths = [root]
        if "tool" in track:
            python_paths.append(track["tool"])
        launch = {
            "python": track["python"],
            "python_paths": [str(path) for path in python_paths],
            "library_paths": [str(path) for path in [libraries, *dependencies]],
            "cudnn_library_dir": str(libraries),
            "cudnn_build": cell.expected_cudnn,
        }
        run_env = _launch_environment(env, launch)
        record = cell_dir / "runtime.json"
        request = cell_dir / "request.json"
        result = cell_dir / ("benchmarks" if suite else "benchmark.json")
        command, output = ("suite", "--output-dir") if suite else ("bench", "--output")
        row["requirements"] = track["requirements"]
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        row.update(status="setup_failed", reason=str(exc))
        return
    with tempfile.TemporaryDirectory(prefix="optimize-cudnn-unverified-") as folder:
        staged = Path(folder) / result.name
        _json_write(request, {"runtime": asdict(cell), "libraries": str(libraries), "record": str(record),
                              "arguments": [command, *args, output, str(staged)]})
        failure = None
        try:
            _run([track["python"], "-m", "optimize_cudnn.matrix", str(request)], run_env, log)
        except (OSError, RuntimeError) as exc:
            failure = exc
        files = sorted(staged.glob("*.json")) if suite else [staged] if staged.is_file() else []
        observed = None
        try:
            if record.is_file():
                observed = json.loads(record.read_text())
                if not isinstance(observed, dict):
                    raise RuntimeError("Invalid runtime record.")
            if not files:
                raise failure or RuntimeError(f"Benchmark did not write the expected artifacts. See {log}.")
            if not observed or observed.get("verification") != "verified":
                reason = observed.get("verification_error") if observed else None
                raise RuntimeError(reason or f"Worker did not confirm its final cuDNN runtime. See {log}.")
            counts = _verify_results(files, cell, libraries)
            status = "complete" if counts.get("ok") else "skipped"
            if counts.get("error") or counts.get("invalid_runtime") or failure:
                status = "partial" if counts.get("ok") and suite else "benchmark_failed"
            row.update(status=status, reason=str(failure) if failure else None,
                       observed=observed, benchmark_statuses=counts)
            if status in {"complete", "partial"}:
                row["evidence_sha256"] = _evidence_digest(files, launch, Path(track["requirements"]))
                row["launch"] = launch
        except (OSError, RuntimeError, ValueError) as exc:
            _invalidate_results(files, str(exc))
            row.update(status="benchmark_failed" if observed else "preflight_failed",
                       reason=str(exc), observed=observed)
        if files:
            shutil.move(staged, result)
            row["result"] = str(result)


def _invalidate_results(files: list[Path], error: str) -> None:
    for path in files:
        try:
            data = json.loads(path.read_text())
        except ValueError:
            data = None
        if not isinstance(data, dict):
            path.replace(path.with_suffix(".json.invalid"))
            _json_write(path, {"status": "invalid_runtime", "runtime_verification_error": error})
        elif data.get("status") == "ok":
            data.update(status="invalid_runtime", runtime_verification_error=error)
            _json_write(path, data)


def _launch_environment(env: dict[str, str], launch: dict) -> dict[str, str]:
    return dict(
        env,
        PYTHONPATH=os.pathsep.join(launch["python_paths"]),
        LD_LIBRARY_PATH=os.pathsep.join(launch["library_paths"]),
        OPTIMIZE_CUDNN_RUNTIME_ROOT=launch["cudnn_library_dir"],
        OPTIMIZE_CUDNN_RUNTIME_BUILD=launch["cudnn_build"],
    )


def launch_runtime(manifest: Path, cell_number: int, cli_args: list[str]) -> int:
    """Run a workload in a previously verified matrix environment."""
    rows = json.loads(Path(manifest).read_text())
    if not 1 <= cell_number <= len(rows):
        raise ValueError(f"Matrix cell {cell_number} is not in {manifest}.")
    row = rows[cell_number - 1]
    if row.get("status") not in {"complete", "partial"} or not row.get("launch"):
        raise ValueError(f"Matrix cell {cell_number} has no verified runtime.")
    launch = row["launch"]
    expected = row["bundled_cudnn"] if row["cudnn"] == "bundled" else row["cudnn"]
    if launch.get("cudnn_build") != expected:
        raise ValueError("Matrix launcher and verified cuDNN build do not match.")
    env = _launch_environment(_environment(), launch)
    fields = {field: row[field] for field in MatrixCell.__dataclass_fields__}
    with tempfile.TemporaryDirectory(prefix="optimize-cudnn-launch-") as folder:
        root = Path(folder)
        request = root / "request.json"
        _json_write(request, {"runtime": fields, "libraries": launch["cudnn_library_dir"],
                              "record": str(root / "runtime.json"), "arguments": ["run", *cli_args]})
        try:
            return subprocess.run([launch["python"], "-m", "optimize_cudnn.matrix", str(request)],
                                  env=env, check=False).returncode
        except OSError as exc:
            raise ValueError(f"Could not launch matrix cell {cell_number}: {exc}") from exc


def _verify_results(files: list[Path], cell: MatrixCell, libraries: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in files:
        result = json.loads(path.read_text())
        if not isinstance(result, dict):
            raise ValueError(f"Malformed benchmark {path}.")
        status = result.get("status", "error")
        if not isinstance(status, str):
            raise ValueError(f"Invalid benchmark status in {path}.")
        counts[status] = counts.get(status, 0) + 1
        if status != "ok":
            continue
        stack = result.get("stack", {})
        if not isinstance(stack, dict):
            raise ValueError(f"Invalid benchmark stack in {path}.")
        loaded = stack.get("cudnn_library_paths", [])
        expected = list(Version(cell.expected_cudnn).release[:3])
        reported_torch = stack.get("torch")
        if (stack.get("cuda") != cell.cuda or not isinstance(reported_torch, str)
                or Version(reported_torch).public != Version(cell.torch).public
                or stack.get("cudnn_runtime") != expected or stack.get("cudnn_overlay") != cell.expected_cudnn
                or stack.get("cudnn_package") not in (None, cell.expected_cudnn)
                or not isinstance(loaded, list) or not loaded
                or not all(isinstance(name, str) and Path(name).resolve().is_relative_to(libraries.resolve())
                           for name in loaded)):
            raise RuntimeError(f"Benchmark {path} did not confirm the selected cuDNN runtime.")
    return counts


def _mapped_paths(prefix: str) -> set[Path]:
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[-1].startswith("/") and Path(fields[-1]).name.startswith(prefix):
            if fields[-1].endswith(" (deleted)"):
                raise RuntimeError(f"Mapped library was deleted: {fields[-1]}.")
            paths.add(Path(fields[-1]).resolve())
    return paths


def _cuda_runtime(cuda: str) -> dict[str, str]:
    # torch.version.cuda is the compile target. Query the actual Linux runtime.
    versions = {}
    for path in sorted(_mapped_paths("libcudart.so.")):
        runtime = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD)
        version = ctypes.c_int()
        if runtime.cudaRuntimeGetVersion(ctypes.byref(version)) != 0:
            raise RuntimeError(f"Could not query CUDA runtime at {path}.")
        versions[str(path)] = f"{version.value // 1000}.{version.value % 1000 // 10}"
    if set(versions.values()) != {cuda}:
        raise RuntimeError(f"Expected CUDA {cuda}. Found mapped CUDA runtimes {versions}.")
    return versions


def _mapped_libraries(library_dir: Path) -> list[str]:
    paths = _mapped_paths("libcudnn")
    if not paths or any(not path.is_relative_to(library_dir) for path in paths):
        raise RuntimeError(f"Unexpected loaded cuDNN library paths: {sorted(map(str, paths))}.")
    return sorted(map(str, paths))


def _worker(path: Path) -> None:
    request = json.loads(path.read_text())
    args = request.get("arguments") or [""]
    if "--" in args:
        args = args[:args.index("--")]
    if args[0] == "bench" and ("--engine-trace" in args or any("heuristic-" in arg for arg in args)):
        from .native import load
        load()
    if args[0] == "run":
        from .profiles import read_profile
        profile = Path(args[args.index("--profile-file") + 1]) if "--profile-file" in args else None
        if any(str(row.get("policy")).startswith("heuristic-") for row in read_profile(profile)["entries"]):
            from .native import load
            from .runtime import UnsupportedPolicy
            try:
                load()
            except (UnsupportedPolicy, OSError):
                pass
    import torch
    import torchvision

    cell = MatrixCell(**request["runtime"])
    libraries = Path(request["libraries"]).resolve()
    if torch.version.cuda != cell.cuda or Version(torch.__version__).public != Version(cell.torch).public:
        raise RuntimeError(f"Unexpected Torch {torch.__version__} CUDA {torch.version.cuda}.")
    if Version(torchvision.__version__).public != Version(cell.torchvision).public:
        raise RuntimeError(f"Unexpected torchvision {torchvision.__version__}.")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot initialize the CUDA driver on the selected GPU.")
    raw_cudnn = torch.backends.cudnn.version()
    expected = Version(cell.expected_cudnn).release[:3]
    selected_metadata = [dist.version for dist in distributions(path=[str(libraries.parents[2])])
                         if dist.name and canonicalize_name(dist.name) == canonicalize_name(cell.cudnn_package)]
    if selected_metadata != [cell.expected_cudnn]:
        raise RuntimeError(f"cuDNN wheel metadata reports {selected_metadata}, expected {cell.expected_cudnn}.")
    runtime = tuple(torch._C._cudnn.getRuntimeVersion())
    if runtime != expected:
        raise RuntimeError(f"Expected cuDNN {expected}; Torch loaded {runtime}.")
    observed = {
        "torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
        "cudnn": cell.expected_cudnn, "cudnn_api_version": raw_cudnn,
        "cudnn_compile_version": list(torch._C._cudnn.getCompileVersion()),
        "cuda_runtimes": _cuda_runtime(cell.cuda),
        "gpu_arches": torch.cuda.get_arch_list(), "cudnn_paths": _mapped_libraries(libraries),
        "verification": "preflight",
    }
    _json_write(Path(request["record"]), observed)
    sys.argv = ["optimize-cudnn", *request["arguments"]]
    try:
        runpy.run_module("optimize_cudnn", run_name="__main__", alter_sys=True)
    finally:
        try:
            observed.update(cudnn_paths=_mapped_libraries(libraries), cuda_runtimes=_cuda_runtime(cell.cuda),
                            verification="verified")
        except (OSError, RuntimeError) as exc:
            observed.update(verification="invalid_runtime", verification_error=str(exc))
            raise
        finally:
            _json_write(Path(request["record"]), observed)


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
