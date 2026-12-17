"""Scope channels-last propagation to one matching module without rewriting its parameters."""
from __future__ import annotations

from contextlib import contextmanager
from weakref import WeakSet


@contextmanager
def channels_last(*, shape, batch_size, device, fingerprint, module=None):
    import torch

    from .runtime import UnsupportedPolicy
    from .workloads import _architecture

    if len(shape) != 2 or not fingerprint:
        raise UnsupportedPolicy("channels-last requires a measured 2D image model")
    expected_device = torch.device(device)
    if expected_device.type == "cuda" and expected_device.index is None:
        expected_device = torch.device("cuda", torch.cuda.current_device())
    handles = []
    seen = WeakSet()
    stats = {"calls": 0}

    def matches(args):
        return (
            args and isinstance(args[0], torch.Tensor) and args[0].ndim == 4
            and args[0].device == expected_device and args[0].is_floating_point()
            and 0 < args[0].size(0) <= batch_size and tuple(args[0].shape[2:]) == tuple(shape)
        )

    def convert(current, args):
        if matches(args):
            stats["calls"] += 1
            return (args[0].contiguous(memory_format=torch.channels_last), *args[1:])

    def discover(current, args):
        if not matches(args) or current in seen:
            return
        seen.add(current)
        if _architecture(current) == fingerprint:
            # Unregister the discovery hook immediately. Only this exact root
            # receives the local hook on subsequent invocations.
            handles[0].remove()
            handles.append(current.register_forward_pre_hook(convert))
            if not args[0].is_contiguous(memory_format=torch.channels_last):
                return convert(current, args)

    try:
        if module is None:
            handles.append(torch.nn.modules.module.register_module_forward_pre_hook(discover))
        else:
            if _architecture(module) != fingerprint:
                raise UnsupportedPolicy("Model structure differs from the measured channels-last workload")
            handles.append(module.register_forward_pre_hook(convert))
        yield stats
    finally:
        for handle in handles:
            handle.remove()
