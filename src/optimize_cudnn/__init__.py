"""Measured PyTorch/cuDNN optimization for NVIDIA GPUs."""

from .profiles import adaptive, choose_policy
from .replay import enable

__all__ = ["enable", "adaptive", "choose_policy"]
__version__ = "0.3.0"
