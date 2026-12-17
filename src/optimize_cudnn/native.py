"""Opt-in Linux adapter for cuDNN 9 backend heuristics and execution plan tracing."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .runtime import UnsupportedPolicy

MODES = {"heuristic-a": 1, "heuristic-b": 2, "heuristic-fallback": 3}
_library = None


def _headers():
    roots = [Path(path) / "nvidia" for path in sys.path if path]
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    dirs = [base / subdir / "include" for base in roots
            for subdir in ("cudnn", "cuda_runtime", "cuda_nvcc", "cu13")]
    dirs += [cuda / "include", Path("/usr/include")]
    return list(dict.fromkeys(p.resolve() for p in dirs if p.is_dir()))


def preload_overlay():
    """Load the requested local matrix build before PyTorch resolves its dependencies."""
    root = os.environ.get("OPTIMIZE_CUDNN_RUNTIME_ROOT")
    if root and "torch" not in sys.modules:
        ctypes.CDLL(str(Path(root).resolve() / "libcudnn.so.9"), mode=ctypes.RTLD_LOCAL)


def load():
    """Build in a private temporary directory. No writes to CUDA, torch or the OS."""
    global _library
    if _library is not None:
        return _library
    if not sys.platform.startswith("linux") or "torch" in sys.modules:
        raise UnsupportedPolicy("Native mode needs a fresh Linux process before importing torch. Use the CLI.")
    try:
        version = metadata.version("torch")
        cuda = version.partition("+cu")[2]
        # The generic PyPI torch distribution may lack a +cu suffix.
        families = [key.removeprefix("nvidia-cudnn-cu") for key in
                    ("nvidia-cudnn-cu11", "nvidia-cudnn-cu12", "nvidia-cudnn-cu13")
                    if any(req.startswith(key) for req in metadata.requires("torch") or ())]
        family = cuda[:2] if cuda else (families[0] if len(families) == 1 else "12")
        installed = metadata.version("nvidia-cudnn-cu" + family)
    except metadata.PackageNotFoundError as error:
        raise UnsupportedPolicy("Native mode needs PyTorch and NVIDIA cuDNN 9 wheel metadata") from error
    if installed.split(".")[0] != "9":
        raise UnsupportedPolicy("Only cuDNN 9 has been validated for native mode")
    compiler = shutil.which("c++")
    if not compiler:
        raise UnsupportedPolicy("Native mode needs a C++17 compiler")
    with tempfile.TemporaryDirectory(prefix="optimize-cudnn-") as directory:
        binary = Path(directory) / "heuristics.so"
        build = subprocess.run(
            [compiler, "-std=c++17", "-O2", "-shared", "-fPIC",
             *[f"-I{path}" for path in _headers()], str(Path(__file__).with_name("heuristics.cpp")),
             "-o", str(binary), "-ldl"], text=True, capture_output=True,
        )
        if build.returncode:
            raise UnsupportedPolicy(
                "Native mode needs matching cuDNN/CUDA headers including crt/host_defines.h. "
                "For CUDA 12 install nvidia-cuda-nvcc-cu12. " + build.stderr[-1200:]
            )
        lib = ctypes.CDLL(str(binary), mode=ctypes.RTLD_GLOBAL)
    preload_overlay()
    lib.oc_count.restype = ctypes.c_longlong
    lib.oc_plan.restype = ctypes.c_char_p
    lib.oc_plan.argtypes = [ctypes.c_int]
    _library = lib
    return lib


@contextmanager
def heuristic(policy):
    lib = load()
    lib.oc_mode(MODES[policy])
    try:
        yield
    finally:
        lib.oc_mode(0)


def stats():
    return {"overrides": _library.oc_count()} if _library else {}


def _summarize(raw):
    grouped = {}
    for text in raw:
        try:
            plan = json.loads(text)
            graph = plan["operationGraph"]
            engine = plan["engine"]
            if not isinstance(graph, dict) or not isinstance(engine, dict):
                continue
            # Some backends serialize compiled cubins alongside their metadata.
            # Retain only the identifiers needed to rebuild a candidate.
            engine = {k: engine[k] for k in ("engineId", "knobChoices", "smVersion") if k in engine}
            if type(engine.get("engineId")) is not int:
                continue
            signature = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()
            key = (signature, json.dumps(engine, sort_keys=True))
            row = grouped.setdefault(key, {
                "signature": signature, "graph": graph, "engine": engine, "calls": 0,
            })
            row["calls"] += 1
        except (ValueError, KeyError, TypeError):
            continue
    return list(grouped.values())


@contextmanager
def capture():
    """Read executed plans only in the untimed profiler step."""
    plans = []
    if _library is None:
        yield plans
        return
    _library.oc_trace(1)
    try:
        yield plans
    finally:
        count = _library.oc_trace(0)
        plans.extend(_summarize(_library.oc_plan(index) for index in range(count)))
