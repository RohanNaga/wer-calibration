"""Count IRT with an unpenalized offset per domain; see the cross-corpus protocol in docs/experiment_plan.md."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from wercal.irt.counts import CountIRT, _solve, item_keys

# irt1d_c: theta + c - b. irt2d_c: a1*theta1 + a2*theta2 + c - b. irt2d_r: theta1 + l*theta2 + c - b (report Eq. 4).
FORMS = {"irt1d_c": (1, 0), "irt2d_c": (2, 2), "irt2d_r": (2, 1)}  # (abilities, free loadings per item)


def unpack(x, m, u, d, k, free):
    theta, offset, b = x[:m * k].reshape(m, k), x[m * k:m * k + d], x[m * k + d:m * k + d + u]
    loadings = np.zeros((u, k))
    loadings[:, 0] = 1
    if free:
        loadings[:, k - free:] = x[m * k + d + u:].reshape(u, free)
    return theta, offset, b, loadings


def objective(x, m, u, d, k, free, mi, ii, domain, n, correct, strength):
    """Penalized negative log likelihood and gradient; `domain` is the domain index of each item."""
    theta, offset, b, loadings = unpack(x, m, u, d, k, free)
    prior = np.zeros(k)
    prior[0] = 1
    z = (theta[mi] * loadings[ii]).sum(axis=1) + offset[domain[ii]] - b[ii]
    delta = (loadings - prior)[:, k - free:]
    loss = (n * np.logaddexp(0, z) - correct * z).sum()
    loss += strength / 2 * (np.square(theta).sum() + np.square(b).sum() + np.square(delta).sum())
    residual = n * expit(z) - correct
    per_item = np.bincount(ii, residual, u)
    g_theta = strength * theta
    for axis in range(k):
        g_theta[:, axis] += np.bincount(mi, residual * loadings[ii, axis], m)
    g_load = strength * delta
    for j in range(free):
        g_load[:, j] += np.bincount(ii, residual * theta[mi, k - free + j], u)
    return loss, np.r_[g_theta.ravel(), np.bincount(domain, per_item, d), strength * b - per_item, g_load.ravel()]


@dataclass
class OffsetIRT(CountIRT):
    """`regularization` is used for insertions and eta; `strength` is the ridge of the correctness model."""
    form: str = "irt1d_c"
    strength: float = 0.3

    def fit(self, reference: pd.DataFrame):
        k, free = FORMS[self.form]
        self.dimensions = 1
        super().fit(reference)  # for the insertion part; the correctness part is replaced below
        self.dimensions = k
        keys = item_keys(reference)
        models = {model: i for i, model in enumerate(sorted(reference.model.unique()))}
        mi = reference.model.map(models).to_numpy()
        ii = np.array([self.items[key] for key in keys])
        domains = sorted({key[:2] for key in self.items})
        domain = np.array([domains.index(key[:2]) for key in self.items])
        n = reference.n_ref.to_numpy(dtype=float)
        correct = n - reference["sub"].to_numpy() - reference["del"].to_numpy()
        m, u, d = len(models), len(self.items), len(domains)
        rng = np.random.default_rng(self.seed)
        x = np.zeros(m * k + d + u + u * free)
        x[:m * k] = rng.normal(0, 0.1, m * k)
        for j in range(d):
            rows = domain[ii] == j
            x[m * k + j] = np.log((correct[rows].sum() + 1) / ((n - correct)[rows].sum() + 1))
        if free:
            prior = np.zeros((u, k))
            prior[:, 0] = 1
            x[m * k + d + u:] = (prior[:, k - free:] + rng.normal(0, 0.1, (u, free))).ravel()
        x = _solve(lambda v: objective(v, m, u, d, k, free, mi, ii, domain, n, correct, self.strength), x)
        self.theta, self.offset, b, self.loadings = unpack(x, m, u, d, k, free)
        self.difficulty = b - self.offset[domain]
        return self

    def ability(self, source: pd.DataFrame) -> np.ndarray:
        eta = super().ability(source)[-1]  # the insertion part does not depend on the correctness part
        index = np.array([self.items[key] for key in item_keys(source)])
        n = source.n_ref.to_numpy(dtype=float)
        correct = n - source["sub"].to_numpy() - source["del"].to_numpy()
        a, b = self.loadings[index], self.difficulty[index]

        def loss(theta):
            z = a @ theta - b
            value = (n * np.logaddexp(0, z) - correct * z).sum() + self.strength / 2 * np.square(theta).sum()
            return value, a.T @ (n * expit(z) - correct) + self.strength * theta

        return np.r_[_solve(loss, np.zeros(self.dimensions)), eta]
