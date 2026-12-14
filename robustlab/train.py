"""Standard and PGD adversarial training."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .attacks import pgd


def train(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epochs: int = 40,
    lr: float = 1e-3,
    batch_size: int = 64,
    adversarial_eps: float = 0.0,
    pgd_steps: int = 7,
    seed: int = 0,
) -> list[float]:
    """Train in place and return the mean loss per epoch.

    With adversarial_eps > 0 every batch is replaced by its PGD adversarial
    counterpart before the update (Madry et al. min-max training).
    """
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True, generator=gen)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        total, count = 0.0, 0
        for xb, yb in loader:
            if adversarial_eps > 0:
                model.eval()
                xb = pgd(model, xb, yb, adversarial_eps, steps=pgd_steps, generator=gen)
            model.train()
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            count += len(yb)
        history.append(total / count)
    model.eval()
    return history


@torch.no_grad()
def _accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return (model(x).argmax(1) == y).float().mean().item()


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, attack=None, **kwargs) -> float:
    """Accuracy on clean inputs, or on inputs perturbed by attack(model, x, y, **kwargs)."""
    model.eval()
    if attack is not None:
        x = attack(model, x, y, **kwargs)
    return _accuracy(model, x, y)
