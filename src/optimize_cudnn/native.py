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


@contextmanager
def legacy_capture(cudnn_version):
    """Trace old cuDNN descriptor edges for one opt-in warm-up and capture."""
    if cudnn_version is None or not 90000 <= cudnn_version < 91000:
        yield
        return
    lib = load()
    if lib.oc_legacy_capture(1) != 0:
        raise RuntimeError("Cannot start overlapping native captures")
    try:
        yield
    finally:
        lib.oc_legacy_capture(0)


def _legacy_plan(record, knob_names):
    """Normalize the cuDNN 9 ABI attribute IDs for one dense PyTorch Conv2d."""
    fields = record["legacy"]
    for base, mode, op, roles in (
        (700, "CONV_FORWARD", "FORWARD", ("W", "X", "Y")),
        (706, "CONV_BWD_DATA", "BACKWARD_DATA", ("W", "dX", "dY")),
        (712, "CONV_BWD_FILTER", "BACKWARD_FILTER", ("dW", "X", "dY")),
    ):
        # The six attributes in each family are alpha, beta, convolution
        # descriptor, filter, input and output (or the corresponding gradient).
        if str(base) not in fields:
            continue
        alpha, beta, conv, w, x, y = (fields[str(base + i)] for i in range(6))
        if (conv["100"] != 0 or conv["101"] != 1 or conv["106"] != 2 or
                conv["104"] != conv["105"] or (alpha, beta) != (1, 0)):
            raise ValueError("Unsupported legacy convolution")
        tensors = []
        for t in (w, x, y):
            if set(t) != {"900", "901", "902", "903", "906"} or len(t["902"]) != 4:
                raise ValueError("Unsupported legacy tensor")
            tensors.append(dict(name=str(t["906"]), dataType={0: "CUDNN_DATA_FLOAT", 2: "CUDNN_DATA_HALF"}[t["901"]],
                                dim=t["902"], stride=t["903"], ptrAlignment=t["900"],
                                isVirtual=False, isByValue=False, vectCount=1, vectDim=-1,
                                reordering="CUDNN_TENSOR_REORDERING_NONE"))
        node = dict(operation=f"CUDNN_BACKEND_OPERATION_CONVOLUTION_{op}_DESCRIPTOR",
                    mode="CUDNN_CROSS_CORRELATION", mathPrec="CUDNN_DATA_FLOAT", alpha=alpha, beta=beta,
                    pad=conv["105"], stride=conv["103"], dilation=conv["102"])
        node.update(zip(roles, (t["name"] for t in tensors)))
        channels = w["902"][1]
        if channels < 1 or x["902"][1] % channels:
            raise ValueError("Invalid legacy group count")
        groups = x["902"][1] // channels
        if groups > 1:
            node["groupCount"] = groups
        graph = dict(finalizeMode=mode, nodes=[node], tensors=sorted(tensors, key=lambda t: int(t["name"])))
        knobs = {knob_names[k]: v for k, v in record["knobs"]}
        return dict(operationGraph=graph, engine=dict(engineId=record["engineId"], knobChoices=knobs))
    raise ValueError("Unsupported legacy operation")


def _summarize(raw):
    grouped = {}
    names = None
    for text in raw:
        try:
            plan = json.loads(text)
            if "legacy" in plan:
                if names is None:
                    from .replay import _knob_ids
                    names = {v: "CUDNN_KNOB_TYPE_" + k for k, v in _knob_ids().items()}
                plan = _legacy_plan(plan, names)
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
        except (ValueError, KeyError, TypeError, IndexError):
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
