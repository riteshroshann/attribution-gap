"""How many published claims does the main test need? Simulate the excess flip rate and the planned test.

Assumed, not measured:
  affected  share of components whose claims the approximation really changes.
  size      how much more often such a claim flips than the resampling floor. 0.5 is a claim near a boundary.
  spread    SD of the excess for unaffected components, from resampling alone. 0.05.
"""

from itertools import product

import numpy as np


def sign_flip_p(values, draws=2000, seed=0):
    """Two-sided sign-flip test. Monte Carlo, because 2^40 sign patterns are too many to list."""
    x = np.asarray(values, float)
    signs = np.random.default_rng(seed).choice([-1, 1], size=(draws, len(x)))
    return (1 + (np.abs(signs @ x) >= abs(x.sum()) - 1e-12).sum()) / (draws + 1)


def power(components, affected, size=0.5, spread=0.05, runs=400, alpha=0.05):
    rng = np.random.default_rng(1)
    hit = rng.random((runs, components)) < affected
    excess = rng.normal(0, spread, (runs, components)) + size * hit
    return np.mean([sign_flip_p(x) <= alpha and x.mean() > 0 for x in excess])


if __name__ == "__main__":
    print("components  affected  mean excess  power")
    for n, a in product((26, 45, 90), (0.0, 0.05, 0.10, 0.20)):
        print(f"{n:10d}  {a:8.2f}  {a * 0.5:11.3f}  {power(n, a):5.2f}")
