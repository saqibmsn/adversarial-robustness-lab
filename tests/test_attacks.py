import json

import pytest
import torch

from robustlab import SmallCNN, fgsm, load_digits_tensors, pgd
from robustlab.experiment import main as experiment_main
from robustlab.train import accuracy, train


@pytest.fixture(scope="module")
def trained():
    torch.manual_seed(0)
    x_tr, y_tr, x_te, y_te = load_digits_tensors(seed=0)
    model = SmallCNN()
    train(model, x_tr, y_tr, epochs=5, seed=0)
    return model, x_te[:200], y_te[:200]


def test_data_shapes_and_range():
    x_tr, y_tr, x_te, y_te = load_digits_tensors()
    assert x_tr.shape[1:] == (1, 8, 8) and len(x_tr) + len(x_te) == 1797
    assert x_tr.min() >= 0 and x_tr.max() <= 1
    assert set(y_te.tolist()) == set(range(10))


@pytest.mark.parametrize("attack", [fgsm, pgd])
@pytest.mark.parametrize("eps", [0.03, 0.1, 0.3])
def test_perturbation_stays_in_epsilon_ball_and_pixel_range(trained, attack, eps):
    model, x, y = trained
    x_adv = attack(model, x, y, eps=eps)
    assert (x_adv - x).abs().max() <= eps + 1e-6
    assert x_adv.min() >= 0 and x_adv.max() <= 1


def test_zero_epsilon_is_identity(trained):
    model, x, y = trained
    assert torch.equal(fgsm(model, x, y, 0.0), x)
    assert torch.equal(pgd(model, x, y, 0.0), x)


def test_attacks_do_not_modify_model(trained):
    model, x, y = trained
    before = [p.detach().clone() for p in model.parameters()]
    pgd(model, x, y, eps=0.1, steps=5)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert not model.training


def test_attacks_reduce_accuracy_and_pgd_is_at_least_as_strong(trained):
    model, x, y = trained
    clean = accuracy(model, x, y)
    gen = torch.Generator().manual_seed(0)
    acc_fgsm = accuracy(model, x, y, fgsm, eps=0.15)
    acc_pgd = accuracy(model, x, y, pgd, eps=0.15, steps=20, generator=gen)
    assert clean > 0.85
    assert acc_fgsm < clean
    assert acc_pgd <= acc_fgsm + 0.02


def test_large_budget_breaks_the_model(trained):
    """Sanity check against gradient masking: an unbounded attack must succeed."""
    model, x, y = trained
    assert accuracy(model, x, y, pgd, eps=0.5, steps=40) < 0.05


def test_quick_experiment_writes_outputs(tmp_path):
    assert experiment_main(["--quick", "--out", str(tmp_path)]) == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert len(metrics["models"]) == 2
    assert (tmp_path / "robustness_curve.png").stat().st_size > 10_000
