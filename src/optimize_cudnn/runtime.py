"""PyTorch backend policies and runtime identity."""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import re
import subprocess
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import RLock

POLICIES = (
    "default",
    "cudnn-benchmark",
    "cudnn-benchmark-all",
    "cudnn-off",
    "channels-last",
    "heuristic-a",
    "heuristic-b",
    "heuristic-fallback",
    "sdpa-math",
    "sdpa-efficient",
    "sdpa-flash",
    "sdpa-cudnn",
)
_SDPA = {
    "sdpa-math": "MATH",
    "sdpa-efficient": "EFFICIENT_ATTENTION",
    "sdpa-flash": "FLASH_ATTENTION",
    "sdpa-cudnn": "CUDNN_ATTENTION",
}
_POLICY_LOCK = RLock()


class UnsupportedPolicy(RuntimeError):
    """The installed PyTorch cannot expose this backend policy."""


@contextmanager
def use_policy(name: str, **layout):
    """Apply public PyTorch settings for the duration of a training run."""
    if name not in POLICIES:
        raise ValueError(f"Unknown policy {name!r}")
    with _POLICY_LOCK:
        if name == "default":
            yield
            return

        if name == "channels-last":
            from .layout import channels_last
            with channels_last(**layout) as stats:
                yield stats
            return

        if name.startswith("heuristic-"):
            from .native import heuristic
            with heuristic(name):
                yield
            return

        import torch

        if name in _SDPA:
            from torch.nn import attention

            backend = getattr(attention.SDPBackend, _SDPA[name], None)
            if backend is None:
                raise UnsupportedPolicy(f"Installed PyTorch does not expose {name}")
            with attention.sdpa_kernel(backend):
                yield
            return

        cudnn = torch.backends.cudnn
        if name == "cudnn-off":
            settings = {"enabled": False}
        else:
            if not cudnn.enabled or not cudnn.is_available():
                raise UnsupportedPolicy("cuDNN convolution benchmarking requires cuDNN")
            settings = {"benchmark": True}
            if name == "cudnn-benchmark-all":
                settings["benchmark_limit"] = 0
        previous = {key: getattr(cudnn, key) for key in settings}
        try:
            for key, value in settings.items():
                setattr(cudnn, key, value)
            yield
        finally:
            for key, value in previous.items():
                setattr(cudnn, key, value)


@lru_cache(maxsize=1)
def _driver_versions() -> tuple[str | None, int | None]:
    driver = None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3, check=True,
        )
        lines = result.stdout.splitlines()
        if lines:
            driver = lines[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass

    api = ctypes.c_int()
    for library in ("libcuda.so.1", "nvcuda.dll"):
        try:
            if ctypes.CDLL(library).cuDriverGetVersion(ctypes.byref(api)) == 0:
                return driver, api.value
        except (OSError, AttributeError):
            continue
    return driver, None


def _loaded_cudnn() -> list[str]:
    try:
        lines = Path("/proc/self/maps").read_text().splitlines()
    except OSError:
        return []
    return sorted({
        path
        for line in lines
        if len(fields := line.split(maxsplit=5)) == 6
        and (path := fields[-1]).startswith("/")
        and re.fullmatch(r"libcudnn(?:_[a-z_]+)?\.so(?:\.\d+)*", Path(path).name)
    })


def _cudnn_version(torch) -> tuple[list[int] | None, list[int] | None]:
    binding = getattr(torch._C, "_cudnn", None)
    if binding is None:
        return None, None
    return list(binding.getRuntimeVersion()), list(binding.getCompileVersion())


def _cudnn_package(cuda_version: str | None, loaded: list[str]) -> str | None:
    if not cuda_version:
        return None
    major = cuda_version.split(".", maxsplit=1)[0]
    for package in (f"nvidia-cudnn-cu{major}", "nvidia-cudnn"):
        try:
            distribution = importlib.metadata.distribution(package)
        except importlib.metadata.PackageNotFoundError:
            continue
        library_root = distribution.locate_file("nvidia/cudnn/lib").resolve()
        if not loaded or all(Path(name).is_relative_to(library_root) for name in loaded):
            return distribution.version
    return None


def get_stack(device: str = "cuda:0") -> dict:
    """Inspect the runtime PyTorch actually loaded and its backend settings."""
    import torch

    selected = torch.device(device)
    gpu = None
    driver = None
    driver_api = None
    cudnn_runtime = None
    cudnn_compile = None
    cudnn_api = None
    if selected.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(selected)
        gpu = {
            "name": props.name,
            "capability": [props.major, props.minor],
            "memory_bytes": props.total_memory,
        }
        driver, driver_api = _driver_versions()
        cudnn_api = torch.backends.cudnn.version()
        cudnn_runtime, cudnn_compile = _cudnn_version(torch)

    loaded = _loaded_cudnn()
    requested_overlay = os.environ.get("OPTIMIZE_CUDNN_RUNTIME_ROOT")
    overlay = None
    if requested_overlay and loaded:
        root = Path(requested_overlay).resolve()
        if all(Path(name).is_relative_to(root) for name in loaded):
            overlay = os.environ.get("OPTIMIZE_CUDNN_RUNTIME_BUILD")
    cuda_backend = torch.backends.cuda
    cudnn = torch.backends.cudnn
    return {
        "platform": sys.platform,
        "arch": platform.machine(),
        "device_type": selected.type,
        "gpu": gpu,
        "driver": driver,
        "driver_api": driver_api,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": cudnn_api,
        "cudnn_runtime": cudnn_runtime,
        "cudnn_compile": cudnn_compile,
        "cudnn_package": _cudnn_package(torch.version.cuda, loaded),
        "cudnn_overlay": overlay,
        "cudnn_library_paths": loaded,
        "settings": {
            "cudnn_enabled": cudnn.enabled,
            "cudnn_benchmark": cudnn.benchmark,
            "cudnn_benchmark_limit": cudnn.benchmark_limit,
            "cudnn_deterministic": cudnn.deterministic,
            "cudnn_allow_tf32": cudnn.allow_tf32,
            "cudnn_fp32_precision": getattr(cudnn, "fp32_precision", None),
            "cudnn_depthwise_kernel": getattr(cudnn, "depthwise_kernel", None),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "sdpa_flash": cuda_backend.flash_sdp_enabled(),
            "sdpa_efficient": cuda_backend.mem_efficient_sdp_enabled(),
            "sdpa_math": cuda_backend.math_sdp_enabled(),
            "sdpa_cudnn": getattr(cuda_backend, "cudnn_sdp_enabled", lambda: None)(),
            "cudnn_v8_disabled": os.environ.get("TORCH_CUDNN_V8_API_DISABLED", ""),
            "cudnn_v8_lru_limit": os.environ.get("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", ""),
            "cudnn_workspace_limit": os.environ.get("CUDNN_CONV_WSCAP_DBG", ""),
        },
    }


def stack_key(stack: dict) -> dict:
    """Keep portable runtime identity while ignoring paths within an environment."""

    identity = {
        key: value for key, value in stack.items()
        if key not in {"cudnn_library_paths", "cudnn_package", "cudnn_overlay"}
    }
    if "cudnn_build" not in identity:
        identity["cudnn_build"] = stack.get("cudnn_overlay") or stack.get("cudnn_package")
    return identity
