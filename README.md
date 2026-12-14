# adversarial-robustness-lab

[![tests](https://github.com/saqibmsn/adversarial-robustness-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/saqibmsn/adversarial-robustness-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

A compact, fully reproducible study of **evasion attacks and adversarial training** in PyTorch. It implements FGSM and PGD from scratch, trains a standard and a PGD adversarially trained CNN, and measures how accuracy degrades as the attacker's budget grows.

The whole experiment runs on a laptop CPU in under a minute with no downloads, because it uses the 8x8 digits set bundled with scikit-learn. That makes it a practical teaching and testing bed: every number below can be regenerated with one command.

![Robustness curves](results/robustness_curve.png)

## Results

Test accuracy (540 held-out images) under a white-box PGD attack with 20 steps and a random start, from `results/metrics.json`:

| Model | eps = 0 | 0.02 | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard training | 98.5% | 96.9% | 89.8% | 56.3% | 19.3% | 2.6% | 0.0% |
| PGD adversarial training (eps = 0.1) | 99.6% | 98.7% | 97.8% | 87.8% | 64.4% | 26.1% | 0.0% |

What the experiment shows:

- **Small perturbations break standard models.** A per-pixel change of 0.1 on a [0, 1] scale cuts the standard model's accuracy from 98.5% to 56.3%.
- **Adversarial training buys robustness at the budget it was trained for.** At eps = 0.1 the robust model keeps 87.8%. On this small dataset clean accuracy did not drop; on larger benchmarks a clean-accuracy cost is typical.
- **Robustness does not extend far beyond the training budget.** Both models reach 0% at eps = 0.3.
- **Sanity checks against gradient masking pass.** PGD is never weaker than FGSM (dashed lines in the figure), and accuracy goes to zero at large budgets, so the robust model's gains come from real robustness rather than from gradients that hide the attack.

## Quick start

```bash
git clone https://github.com/saqibmsn/adversarial-robustness-lab
cd adversarial-robustness-lab
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m robustlab.experiment        # regenerates results/ (about 45 s on CPU)
pytest -q                             # 12 tests
```

## Using the attacks on your own model

```python
from robustlab import fgsm, pgd
from robustlab.train import accuracy

acc_clean = accuracy(model, x, y)
acc_pgd = accuracy(model, x, y, pgd, eps=8 / 255, steps=20)
x_adv = fgsm(model, x, y, eps=8 / 255)
```

Both attacks expect inputs in [0, 1], keep every pixel in range and every perturbation inside the L-infinity ball, and leave the model's weights and train/eval mode untouched. The test suite checks each of these properties.

## Method

| Component | Choice |
|---|---|
| Data | scikit-learn digits, 1,797 images of 8x8 pixels, stratified 70/30 split |
| Model | 2 conv layers (32 and 64 filters), max-pool, 128-unit dense layer |
| Training | Adam, lr 1e-3, batch 64, 40 epochs |
| Adversarial training | Madry et al. min-max training with PGD-7 at eps = 0.1 |
| Evaluation | FGSM and PGD-20 with random start, step size 2.5 eps / steps |

## Project layout

```
robustlab/
  attacks.py      FGSM and PGD
  data.py         dataset loading and splitting
  models.py       SmallCNN
  train.py        standard and adversarial training, accuracy
  experiment.py   reproduces the figure and the table
results/          metrics.json and robustness_curve.png
tests/
```

## References

- I. Goodfellow, J. Shlens, C. Szegedy. Explaining and Harnessing Adversarial Examples. ICLR 2015.
- A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR 2018.
- A. Athalye, N. Carlini, D. Wagner. Obfuscated Gradients Give a False Sense of Security. ICML 2018.

## License

MIT
