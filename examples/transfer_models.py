"""A separate SqueezeNet family for cross-model transfer tests with CIFAR-100."""
from dataclasses import replace

from optimize_cudnn.workloads import build_workload


def squeezenet(**kwargs):
    from torchvision.models import squeezenet1_1

    data = build_workload("resnet18", **kwargs)
    return replace(data, model=squeezenet1_1(weights=None, num_classes=100), model_fingerprint=None)
