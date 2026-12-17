"""Model architectures (D1), registered by name.

Every ReLU is a separate, non-in-place module so that DeepLIFT (rescale) and
Guided Backpropagation hooks apply per layer (ADR-010). Initialisation is
PyTorch's default, made deterministic by building the model under a forked
global RNG seeded with the run's initialisation seed (global state is restored).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable

import torch
from torch import nn

from farel.models.specs import LogisticSpec, MLPSpec, ModelSpec
from farel.registry import Registry

MODELS: Registry[Callable[[ModelSpec, int], nn.Module]] = Registry("model architecture")


@MODELS.register("logistic")
def build_logistic(spec: LogisticSpec, n_features: int) -> nn.Module:
    return nn.Sequential(OrderedDict([("out", nn.Linear(n_features, 1))]))


@MODELS.register("mlp")
def build_mlp(spec: MLPSpec, n_features: int) -> nn.Module:
    layers: list[tuple[str, nn.Module]] = []
    width = n_features
    for i, h in enumerate(spec.hidden):
        layers.append((f"linear{i}", nn.Linear(width, h)))
        layers.append((f"relu{i}", nn.ReLU(inplace=False)))
        width = h
    layers.append(("out", nn.Linear(width, 1)))
    return nn.Sequential(OrderedDict(layers))


def build_model(spec: ModelSpec, n_features: int, init_seed: int) -> nn.Module:
    """Build a float32 model with deterministic default initialisation."""
    if n_features < 1:
        raise ValueError("n_features must be positive")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(init_seed))
        model = MODELS.get(spec.kind)(spec, n_features)
    return model.to(torch.float32)


def n_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def describe(model: nn.Module) -> list[dict[str, object]]:
    """Layer list for run metadata (basic architecture information only)."""
    out = []
    for name, module in model.named_children():
        entry: dict[str, object] = {"name": name, "type": type(module).__name__}
        if isinstance(module, nn.Linear):
            entry.update(in_features=module.in_features, out_features=module.out_features)
        out.append(entry)
    return out
