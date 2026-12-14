"""White-box L-infinity attacks.

Both attacks keep every pixel inside [0, 1] and every perturbation inside
the epsilon ball, and both leave the model's parameters and train/eval mode
untouched.

References
  Goodfellow, Shlens and Szegedy, "Explaining and Harnessing Adversarial
  Examples", ICLR 2015 (FGSM).
  Madry et al., "Towards Deep Learning Models Resistant to Adversarial
  Attacks", ICLR 2018 (PGD).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _loss_grad(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    (grad,) = torch.autograd.grad(loss, x)
    return grad


def fgsm(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    """Fast Gradient Sign Method: one step of size eps along the gradient sign."""
    if eps == 0:
        return x.clone()
    x_adv = x + eps * _loss_grad(model, x, y).sign()
    return x_adv.clamp(0.0, 1.0).detach()


def pgd(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float | None = None,
    steps: int = 20,
    random_start: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Projected Gradient Descent on the cross-entropy loss.

    alpha defaults to 2.5 * eps / steps, the step size suggested by Madry et al.
    """
    if eps == 0:
        return x.clone()
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    x_adv = x.clone().detach()
    if random_start:
        noise = torch.empty_like(x).uniform_(-eps, eps, generator=generator)
        x_adv = (x_adv + noise).clamp(0.0, 1.0)
    for _ in range(steps):
        x_adv = x_adv + alpha * _loss_grad(model, x_adv, y).sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0.0, 1.0).detach()
    return x_adv
