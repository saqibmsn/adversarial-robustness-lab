"""Reproduce the robustness curves in the README.

    python -m robustlab.experiment               # full run, about a minute on CPU
    python -m robustlab.experiment --quick       # smoke test
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from .attacks import fgsm, pgd
from .data import load_digits_tensors
from .models import SmallCNN
from .train import accuracy, train

EPSILONS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]


def run(epochs: int, train_eps: float, seed: int, out: Path) -> dict:
    torch.manual_seed(seed)
    x_tr, y_tr, x_te, y_te = load_digits_tensors(seed=seed)

    models = {}
    for label, eps in (("standard", 0.0), (f"adversarial (PGD, eps={train_eps})", train_eps)):
        torch.manual_seed(seed)
        model = SmallCNN()
        train(model, x_tr, y_tr, epochs=epochs, adversarial_eps=eps, seed=seed)
        models[label] = model

    gen = torch.Generator()
    results = {"epsilons": EPSILONS, "train_eps": train_eps, "epochs": epochs, "seed": seed, "models": {}}
    for label, model in models.items():
        row = {"fgsm": [], "pgd20": []}
        for eps in EPSILONS:
            gen.manual_seed(seed)
            row["fgsm"].append(round(accuracy(model, x_te, y_te, fgsm, eps=eps), 4))
            row["pgd20"].append(
                round(accuracy(model, x_te, y_te, partial(pgd, steps=20, generator=gen), eps=eps), 4)
            )
        results["models"][label] = row

    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    _plot(results, out / "robustness_curve.png")
    return results


def _plot(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"standard": "#9CA3AF"}
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for label, row in results["models"].items():
        color = colors.get(label, "#1F5F99")
        ax.plot(results["epsilons"], row["pgd20"], "-o", color=color, lw=2, ms=4, label=f"{label}, PGD-20")
        ax.plot(results["epsilons"], row["fgsm"], "--", color=color, lw=1.4, alpha=0.8, label=f"{label}, FGSM")
    ax.axvline(results["train_eps"], color="#D1D5DB", lw=1, zorder=0)
    ax.set_xlabel("L-infinity perturbation budget (epsilon, pixels in [0, 1])")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#F3F4F6")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Robustness of a small CNN on 8x8 digits", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--train-eps", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results")
    parser.add_argument("--quick", action="store_true", help="2 epochs, for smoke tests")
    args = parser.parse_args(argv)
    res = run(2 if args.quick else args.epochs, args.train_eps, args.seed, Path(args.out))
    header = "| Model | " + " | ".join(f"eps={e}" for e in res["epsilons"]) + " |"
    print(header)
    print("|---|" + "---:|" * len(res["epsilons"]))
    for label, row in res["models"].items():
        print(f"| {label} (PGD-20) | " + " | ".join(f"{a:.1%}" for a in row["pgd20"]) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
