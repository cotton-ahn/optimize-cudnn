"""Measured PyTorch/cuDNN optimization for NVIDIA GPUs."""

from .profiles import adaptive, choose_policy

__all__ = ["adaptive", "choose_policy"]
__version__ = "0.2.0"
