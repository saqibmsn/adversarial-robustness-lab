"""Data loading.

Uses the 8x8 handwritten digits set bundled with scikit-learn, so every
experiment runs offline in a minute on a laptop CPU, with no downloads.
"""

from __future__ import annotations

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_digits_tensors(test_size: float = 0.3, seed: int = 0):
    """Return (x_train, y_train, x_test, y_test) with pixels scaled to [0, 1]
    and images shaped (N, 1, 8, 8)."""
    digits = load_digits()
    x = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(digits.target, dtype=torch.long)
    idx_train, idx_test = train_test_split(
        range(len(y)), test_size=test_size, random_state=seed, stratify=digits.target
    )
    return x[idx_train], y[idx_train], x[idx_test], y[idx_test]
