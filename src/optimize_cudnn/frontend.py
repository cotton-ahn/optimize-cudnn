"""Tune and replay explicit NVIDIA Frontend engines for user-owned operation graphs."""

from __future__ import annotations

import importlib.metadata
import math
import statistics
from collections.abc import Mapping
from dataclasses import asdict, dataclass

from .runtime import get_stack, stack_key

_FRONTEND_PACKAGE = "nvidia-cudnn-frontend"


@dataclass(frozen=True)
class PlanRecipe:
    """JSON-compatible identity for one engine and its knob settings."""

    signature: str
    stack: dict
    frontend: str
    engine_id: int
    knobs: dict[str, int]
    name: str
    workspace_bytes: int
    median_ms: float
    schema_version: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


def _modules():
    import torch

    # Give PyTorch the first chance to resolve its cuDNN dependency.
    torch.backends.cudnn.version()
    import cudnn

    return torch, cudnn


def _device_for(torch, tensors, expected=None):
    if not isinstance(tensors, Mapping) or not tensors:
        raise ValueError("Expected a nonempty tensor variant pack")
    if any(not isinstance(tensor, torch.Tensor) or not tensor.is_cuda for tensor in tensors.values()):
        raise ValueError("The variant pack must contain CUDA tensors")
    device = next(iter(tensors.values())).device
    if any(tensor.device != device for tensor in tensors.values()) or (expected is not None and device != expected):
        raise ValueError("Every tensor must be on the plan's CUDA device")
    return device


def _respect_determinism(torch, cudnn, graph):
    if torch.are_deterministic_algorithms_enabled() or torch.backends.cudnn.deterministic:
        graph.deselect_numeric_notes([cudnn.numerical_note.NONDETERMINISTIC])


def _layout(tensors):
    return {key: (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype) for key, tensor in tensors.items()}


class PreparedPlan:
    """Rebuilt plan with private device workspace, bound to its creation stream."""

    def __init__(self, graph, index, handle, workspace, variant_pack, cudnn, torch):
        self._graph = graph
        self._index = index
        self._handle = handle
        self._workspace = workspace
        self._device = workspace.device
        self._stream = torch.cuda.current_stream(self._device)
        self._layout = _layout(variant_pack)
        self._cudnn = cudnn
        self._torch = torch

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def close(self):
        if self._handle is not None:
            with self._torch.cuda.device(self._device):
                handle, self._handle = self._handle, None
                try:
                    self._stream.synchronize()
                finally:
                    self._cudnn.destroy_handle(handle)

    def __call__(self, variant_pack):
        if self._handle is None:
            raise RuntimeError("This cuDNN plan has been closed")
        torch = self._torch
        _device_for(torch, variant_pack, self._device)
        if _layout(variant_pack) != self._layout:
            raise ValueError("Variant-pack layouts differ from the prepared cuDNN plan")
        with torch.cuda.device(self._device):
            if torch.cuda.current_stream(self._device) != self._stream:
                raise ValueError("CuDNN plan and workspace are bound to the preparation stream")
            self._graph.execute_plan_at_index(variant_pack, self._workspace, self._index, self._handle)


def autotune_plan(
    graph, variant_pack, references, *, signature: str, max_workspace_bytes: int = 64 * 1024**2,
    warmup: int = 3, repeats: int = 8, max_candidates: int = 32, rtol: float = 1e-3, atol: float = 1e-4,
    engine_configs=(), explore_limit: int = 0, explicit_only: bool = False,
) -> tuple[PlanRecipe | None, list[dict]]:
    """Compare cuDNN engine configs on one graph with caller-provided reference output tensors.

    Build the graph descriptors and mark the output tensors before calling.
    Use fresh scratch output tensors in the variant pack. Timing uses CUDA
    events, and only plans that reproduce every reference can be selected.
    """
    if not signature or min(explore_limit, warmup, max_workspace_bytes, rtol, atol) < 0 or min(repeats, max_candidates) < 1:
        raise ValueError("Invalid signature, workspace cap, timing count, or tolerance")
    if not math.isfinite(rtol) or not math.isfinite(atol):
        raise ValueError("Verification tolerances must be finite")
    torch, cudnn = _modules()
    device = _device_for(torch, variant_pack)
    if not isinstance(references, Mapping) or not references or not references.keys() <= variant_pack.keys():
        raise ValueError("Supply trusted references for every graph output")
    _device_for(torch, references, device)
    for key, reference in references.items():
        output = variant_pack[key]
        if output.shape != reference.shape or output.dtype != reference.dtype:
            raise ValueError("Reference and output tensor shapes and dtypes must match")
        if output.untyped_storage().data_ptr() == reference.untyped_storage().data_ptr():
            raise ValueError("A reference cannot share storage with the output buffer")

    unsupported = (RuntimeError, ValueError, NotImplementedError, cudnn.cudnnGraphNotSupportedError)
    candidates = []
    best = None
    with torch.cuda.device(device), torch.no_grad():
        handle = cudnn.create_handle()
        stream = torch.cuda.current_stream(device)
        try:
            cudnn.set_stream(handle, stream.cuda_stream)
            graph.validate()
            graph.build_operation_graph()
            if not explicit_only:
                try:
                    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
                except cudnn.cudnnGraphNotSupportedError as exc:
                    candidates.append({"status": "heuristics_unavailable", "detail": str(exc)})
            runtime = stack_key(get_stack(str(device)))
            frontend = importlib.metadata.version(_FRONTEND_PACKAGE)
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(repeats)]
            suggested_count = 0 if explicit_only else graph.get_execution_plan_count()
            explicit_indexes = []
            sources = {}
            requests = [("explicit", engine, knobs) for engine, knobs in engine_configs]
            if explore_limit:
                from .explore import enumerate_configs
                requests.extend(("direct", engine, knobs)
                                for engine, knobs in enumerate_configs(graph, explore_limit))
            for source, engine, knobs in requests:
                if len(explicit_indexes) >= max_candidates:
                    break
                try:
                    settings = {cudnn.knob_type.__members__[key]: value for key, value in knobs.items()}
                    graph.create_execution_plan(int(engine), settings)
                    explicit_indexes.append(graph.get_execution_plan_count() - 1)
                    sources[explicit_indexes[-1]] = source
                except (*unsupported, KeyError) as exc:
                    candidates.append({"source": source, "engine_id": engine, "knobs": knobs, "status": "unsupported", "detail": str(exc)})
            indexes = [*explicit_indexes, *range(min(suggested_count, max_candidates - len(explicit_indexes)))]
            _respect_determinism(torch, cudnn, graph)
            for index in indexes:
                entry = {"index": index, "source": sources.get(index, "local"),
                         "name": graph.get_plan_name_at_index(index)}
                candidates.append(entry)
                try:
                    engine, choices = graph.get_engine_and_knobs_at_index(index)
                    knobs = {knob.name: int(setting) for knob, setting in (choices or {}).items()}
                    entry.update(engine_id=engine, knobs=knobs)
                    graph.build_plan_at_index(index)
                    needed = graph.get_workspace_size_plan_at_index(index, handle)
                except unsupported as exc:
                    entry.update(status="unsupported", detail=str(exc))
                    continue
                entry.update(workspace_bytes=needed)
                if needed > max_workspace_bytes or needed > torch.cuda.mem_get_info(device)[0]:
                    entry.update(status="workspace_limit")
                    continue
                workspace = None
                try:
                    workspace = torch.empty(needed, device=device, dtype=torch.uint8)
                    for key in references:
                        output = variant_pack[key]
                        output.fill_(float("nan") if output.is_floating_point() else 0)
                    graph.execute_plan_at_index(variant_pack, workspace, index, handle)
                    for key, reference in references.items():
                        torch.testing.assert_close(variant_pack[key], reference, rtol=rtol, atol=atol)
                    for _ in range(warmup):
                        graph.execute_plan_at_index(variant_pack, workspace, index, handle)
                    for start, end in events:
                        start.record(stream)
                        graph.execute_plan_at_index(variant_pack, workspace, index, handle)
                        end.record(stream)
                    events[-1][1].synchronize()
                    elapsed = statistics.median(start.elapsed_time(end) for start, end in events)
                    entry.update(status="ok", median_ms=elapsed)
                    if best is None or elapsed < best.median_ms:
                        best = PlanRecipe(signature, runtime, frontend, engine, knobs, entry["name"], needed, elapsed)
                except cudnn.cudnnGraphNotSupportedError as exc:
                    entry.update(status="unsupported", detail=str(exc))
                except AssertionError as exc:
                    entry.update(status="quality_failed", detail=str(exc))
                except torch.cuda.OutOfMemoryError:
                    entry.update(status="workspace_oom")
                finally:
                    del workspace
        finally:
            try:
                stream.synchronize()
            finally:
                cudnn.destroy_handle(handle)
    return best, candidates


def prepare_plan(
    graph, variant_pack, recipe: PlanRecipe, *, signature: str, max_workspace_bytes: int = 64 * 1024**2,
) -> PreparedPlan:
    """Rebuild a measured engine for this graph on the exact active software stack."""
    torch, cudnn = _modules()
    device = _device_for(torch, variant_pack)
    frontend = importlib.metadata.version(_FRONTEND_PACKAGE)
    if (
        recipe.schema_version != 1 or signature != recipe.signature or recipe.frontend != frontend
        or recipe.stack != stack_key(get_stack(str(device)))
    ):
        raise ValueError("Recipe belongs to a different graph or runtime")
    with torch.cuda.device(device):
        handle = cudnn.create_handle()
        try:
            cudnn.set_stream(handle, torch.cuda.current_stream(device).cuda_stream)
            graph.validate()
            graph.build_operation_graph()
            choices = {cudnn.knob_type.__members__[key]: value for key, value in recipe.knobs.items()}
            graph.create_execution_plan(recipe.engine_id, choices)
            _respect_determinism(torch, cudnn, graph)
            index = graph.get_execution_plan_count() - 1
            graph.build_plan_at_index(index)
            if graph.get_plan_name_at_index(index) != recipe.name:
                raise ValueError("CuDNN resolved a different engine for this recipe")
            needed = graph.get_workspace_size_plan_at_index(index, handle)
            if needed != recipe.workspace_bytes or needed > max_workspace_bytes:
                raise ValueError("Required workspace differs from the recorded or allowed size")
            workspace = torch.empty(needed, device=device, dtype=torch.uint8)
            return PreparedPlan(graph, index, handle, workspace, variant_pack, cudnn, torch)
        except BaseException:
            cudnn.destroy_handle(handle)
            raise


def observed_configs(comparison: dict, signature: str) -> list[tuple[int, dict[str, int]]]:
    """Collect engine proposals for retesting, never direct cross-runtime replay.

    Pass one group from an analysis report and an exact execution-plan graph
    signature. The caller still supplies a fresh graph, scratch outputs and
    independent numerical references to autotune_plan.
    """
    configs = []
    for graph in comparison["kernel_analysis"].get("execution_plans", []):
        if graph["signature"] != signature:
            continue
        for choice in graph["configurations"]:
            engine = choice["engine"]
            index = engine.get("engineId")
            knobs = engine.get("knobChoices") or {}
            if type(index) is not int or not isinstance(knobs, dict):
                continue
            if not all(isinstance(k, str) and type(v) is int for k, v in knobs.items()):
                continue
            pair = (index, {k.removeprefix("CUDNN_KNOB_TYPE_"): v for k, v in knobs.items()})
            if pair not in configs:
                configs.append(pair)
    return configs
