"""Run with --model examples.custom_model:build from the repository root."""
from dataclasses import replace

from torch import nn
from torchvision.models import resnet34

from optimize_cudnn.workloads import build_workload


def build(**kwargs):
    # Reuse the CIFAR-100 split, transform cache, seed and loader options.
    reference = build_workload("resnet18", **kwargs)
    model = resnet34(weights=None, num_classes=100)
    model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
    model.maxpool = nn.Identity()
    # The plugin loader fingerprints the replacement module tree.
    return replace(reference, model=model, model_fingerprint=None)
