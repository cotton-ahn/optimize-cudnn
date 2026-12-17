"""Built-in training workloads and a plugin interface for additional models."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from torch import nn
    from torch.utils.data import DataLoader


DEFAULT_SHAPES: dict[str, tuple[tuple[int, ...], ...]] = {
    "resnet18": ((32, 32), (96, 96)),
    "mobilenet_v3_small": ((32, 32), (96, 96)),
    "vit_tiny": ((64, 64), (128, 128)),
    "gpt_small": ((64,), (128,)),
    "unet": ((96, 96), (160, 160)),
}

DEFAULT_BATCH_SIZES: dict[str, tuple[int, ...]] = {
    "resnet18": (32, 64),
    "mobilenet_v3_small": (32, 64),
    "vit_tiny": (16, 32),
    "gpt_small": (16, 32),
    "unet": (4, 8),
}

Task = Literal["classification", "segmentation", "language"]


@dataclass(frozen=True)
class Workload:
    """A model and its CPU (inputs, targets) batches for a supervised task.

    Models return logits in [B,C], [B,C,H,W], or [B,T,V] order for
    classification, segmentation, and language, respectively. For plugins,
    set dataset to a stable ID for both splits. Set complete_dataset=False
    for a subset. Override model_fingerprint when a custom forward depends
    on configuration absent from the module tree and parameter shapes.
    """

    model: nn.Module
    train_loader: DataLoader
    eval_loader: DataLoader
    task: Task
    ignore_index: int = -100
    num_classes: int | None = None
    dataset: str | None = None
    model_fingerprint: str | None = None
    complete_dataset: bool = True


def _architecture(model: nn.Module) -> str:
    """Separate structurally different models while keeping seeds comparable."""
    from torch.nn.parameter import is_lazy

    digest = hashlib.sha256()
    for name, layer in model.named_modules():
        kind = type(layer)
        digest.update(f"{name}:{kind.__module__}.{kind.__qualname__}:{layer.extra_repr()}\n".encode())
    for name, value in model.state_dict(keep_vars=True).items():
        # Lazy layers infer dimensions on the first batch. Modules can
        # also store arbitrary non-tensor metadata through get_extra_state.
        if hasattr(value, "requires_grad"):
            shape = None if is_lazy(value) else tuple(value.shape)
            digest.update(f"{name}:{shape}:{value.dtype}:{value.requires_grad}\n".encode())
    return digest.hexdigest()


def build_workload(
    name: str,
    shape: tuple[int, ...],
    batch_size: int,
    data_dir: Path,
    seed: int,
    *,
    workers: int = 0,
    download: bool = False,
    train_limit: int | None = None,
    eval_limit: int | None = None,
    cache_dir: Path | None = None,
    pin_memory: bool = False,
) -> Workload:
    """Prepare or open the data and build a reproducibly initialized model.

    A custom module:callable accepts these keyword arguments with the
    exception of name and returns a Workload.
    """
    if not shape or any(dimension <= 0 for dimension in shape):
        raise ValueError("All input dimensions must be positive.")
    if batch_size < 1 or workers < 0:
        raise ValueError("Batch size must be positive and workers must be non-negative.")
    if any(limit is not None and limit < 1 for limit in (train_limit, eval_limit)):
        raise ValueError("Train and evaluation limits must be positive.")

    data_dir = Path(data_dir).expanduser()
    cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else data_dir / "prepared"
    if name not in DEFAULT_SHAPES:
        module_name, separator, attribute = name.partition(":")
        if not (module_name and separator and attribute):
            raise ValueError(f"Unknown workload {name!r}. Use a built-in name or module:callable.")
        builder = getattr(import_module(module_name), attribute)
        workload = builder(
            shape=shape,
            batch_size=batch_size,
            data_dir=data_dir,
            seed=seed,
            workers=workers,
            download=download,
            train_limit=train_limit,
            eval_limit=eval_limit,
            cache_dir=cache_dir,
            pin_memory=pin_memory,
        )
        if not isinstance(workload, Workload):
            raise TypeError(f"{name!r} must return an optimize_cudnn.workloads.Workload.")
        if workload.task not in ("classification", "segmentation", "language"):
            raise ValueError(f"Unsupported workload task {workload.task!r}.")
        if workload.task == "segmentation" and not workload.num_classes:
            raise ValueError("Segmentation plugins must set num_classes.")
        return replace(
            workload,
            model_fingerprint=workload.model_fingerprint or _architecture(workload.model),
            complete_dataset=bool(
                workload.dataset and workload.complete_dataset and train_limit is None and eval_limit is None
            ),
        )

    validate_shape(name, shape)
    import torch
    from torch.utils.data import DataLoader

    from ._workload_data import complete_splits, image_splits, language_splits
    from ._workload_models import build_model

    task: Task = "classification"
    num_classes = 100
    ignore_index = -100
    if name == "gpt_small":
        task = "language"
        train_set, eval_set, num_classes, dataset = language_splits(
            data_dir, shape[0], seed, train_limit, eval_limit, download
        )
    else:
        if name == "unet":
            task = "segmentation"
            num_classes = 2
            ignore_index = 255
        train_set, eval_set = image_splits(
            task, data_dir, cache_dir, (shape[0], shape[1]), seed, train_limit, eval_limit, download
        )
        dataset = f"{train_set.label}:{train_set.fingerprint}/{eval_set.label}:{eval_set.fingerprint}"

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = build_model(name, shape, num_classes)

    loader_options = {
        "batch_size": batch_size,
        "num_workers": workers,
        "persistent_workers": workers > 0,
        "pin_memory": pin_memory,
    }
    train_loader = DataLoader(
        train_set, shuffle=True, generator=torch.Generator().manual_seed(seed), **loader_options
    )
    eval_loader = DataLoader(
        eval_set, shuffle=False, generator=torch.Generator().manual_seed(seed), **loader_options
    )
    complete = train_limit is None and eval_limit is None and complete_splits(task, data_dir)
    return Workload(
        model, train_loader, eval_loader, task, ignore_index, num_classes, dataset,
        model_fingerprint=_architecture(model), complete_dataset=complete,
    )


def validate_shape(name: str, shape: tuple[int, ...]) -> None:
    """Validate geometry for a built-in model before dataset preparation."""
    if name == "gpt_small":
        if len(shape) != 1 or shape[0] < 1:
            raise ValueError("GPT expects one positive sequence length.")
        return
    minimum_size = {"resnet18": 16, "mobilenet_v3_small": 32, "vit_tiny": 8, "unet": 8}[name]
    if len(shape) != 2 or min(shape) < minimum_size:
        raise ValueError(f"{name} expects height and width of at least {minimum_size} pixels.")
    if name == "vit_tiny" and any(dimension % 8 for dimension in shape):
        raise ValueError("ViT height and width must be multiples of its 8-pixel patch size.")
