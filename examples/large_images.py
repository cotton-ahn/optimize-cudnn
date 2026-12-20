"""Full ImageNet-style stems on the repository's resized CIFAR-100 splits."""
from dataclasses import replace

from optimize_cudnn.workloads import build_workload


def resnet50(**kwargs):
    import torch
    from torchvision.models import resnet50 as build

    data = build_workload("resnet18", **kwargs)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(kwargs["seed"])
        model = build(weights=None, num_classes=100)
    return replace(data, model=model, model_fingerprint=None)
