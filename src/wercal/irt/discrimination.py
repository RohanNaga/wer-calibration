"""1D count IRT with a free discrimination per utterance: frozen 2D IRT without the second axis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from wercal.irt.counts import CountIRT, _solve, item_keys


def binomial_objective(x, m, mi, ii, n, correct, penalty, loading_penalty):
    """Penalized negative log likelihood and gradient in x = [theta (m), difficulty (u), discrimination (u)]."""
    u = (len(x) - m) // 2
    theta, difficulty, a = x[:m], x[m:m + u], x[m + u:]
    z = a[ii] * theta[mi] - difficulty[ii]
    loss = (n * np.logaddexp(0, z) - correct * z).sum()
    loss += penalty / 2 * (np.square(theta).sum() + np.square(difficulty).sum())
    loss += loading_penalty / 2 * np.square(a - 1).sum()
    residual = n * expit(z) - correct
    gradient = np.r_[penalty * theta, penalty * difficulty, loading_penalty * (a - 1)]
    np.add.at(gradient, mi, residual * a[ii])
    np.add.at(gradient, m + ii, -residual)
    np.add.at(gradient, m + u + ii, residual * theta[mi])
    return loss, gradient


@dataclass
class DiscriminationIRT(CountIRT):
    loading_regularization: float | None = None  # ridge on a_i - 1; default is the main ridge, as in 2D IRT

    def fit(self, reference: pd.DataFrame):
        if self.dimensions != 1:
            raise ValueError("discrimination-only IRT has one ability")
        super().fit(reference)  # 1D fit; its insertion part does not depend on the binomial part
        keys = item_keys(reference)
        models = {model: i for i, model in enumerate(sorted(reference.model.unique()))}
        mi = reference.model.map(models).to_numpy()
        ii = np.array([self.items[key] for key in keys])
        n = reference.n_ref.to_numpy(dtype=float)
        correct = n - reference["sub"].to_numpy() - reference["del"].to_numpy()
        m, u = len(models), len(self.items)
        # Same random start as 2D IRT: small theta, zero difficulty, loading noise around 1.
        rng = np.random.default_rng(self.seed)
        start = np.zeros(m + 2 * u)
        start[:m] = rng.normal(0, 0.1, m)
        start[m + u:] = 1 + rng.normal(0, 0.1, u)
        strength = self.regularization if self.loading_regularization is None else self.loading_regularization
        x = _solve(lambda v: binomial_objective(v, m, mi, ii, n, correct, self.regularization, strength), start)
        self.theta, self.difficulty = x[:m].reshape(m, 1), x[m:m + u]
        self.loadings = x[m + u:].reshape(u, 1)
        return self
