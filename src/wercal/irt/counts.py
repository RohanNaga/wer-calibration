"""Regularized binomial Rasch/MIRT plus Poisson insertion counts.

Correct reference words are n_ref - sub - del. Insertions have their own
Poisson likelihood with n_ref exposure, so predicted WER may exceed one.
The 2D extension learns item loadings; axes are not intrinsically identifiable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


def _solve(function, initial):
    result = minimize(function, initial, jac=True, method="L-BFGS-B",
                      options={"maxiter": 20000, "ftol": 1e-10, "gtol": 1e-5, "maxls": 50})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"IRT optimization failed: {result.message}")
    return result.x


def item_keys(rows: pd.DataFrame) -> list[tuple[str, str, str]]:
    return list(rows[["dataset", "split", "utt_id"]].itertuples(index=False, name=None))


@dataclass
class CountIRT:
    dimensions: int = 1
    regularization: float = 1.0
    seed: int = 0

    def fit(self, reference: pd.DataFrame):
        """Fit reference models only, using their responses on source and target items."""
        if self.dimensions not in {1, 2} or self.regularization <= 0:
            raise ValueError("IRT requires 1 or 2 dimensions and positive regularization")
        models = sorted(reference.model.unique())
        if len(models) < 2:
            raise ValueError("IRT requires at least two reference models")
        keys = item_keys(reference)
        self.items = {key: i for i, key in enumerate(sorted(set(keys)))}
        model_index = {model: i for i, model in enumerate(models)}
        mi = reference.model.map(model_index).to_numpy()
        ii = np.array([self.items[key] for key in keys])
        n = reference.n_ref.to_numpy(dtype=float)
        correct = n - reference["sub"].to_numpy() - reference["del"].to_numpy()
        inserts = reference["ins"].to_numpy(dtype=float)
        m, u, k, penalty = len(models), len(self.items), self.dimensions, self.regularization
        rng = np.random.default_rng(self.seed)
        # Rasch fixes loading=1; MIRT learns loadings with priors around first axis=1, second=0.
        prior = np.zeros((u, k))
        prior[:, 0] = 1
        size = m * k + u + (u * k if k > 1 else 0)
        initial = np.zeros(size)
        initial[:m*k] = rng.normal(0, 0.1, m*k)
        if k > 1:
            initial[m*k+u:] = (prior + rng.normal(0, 0.1, (u, k))).ravel()

        def unpack(x):
            theta = x[:m*k].reshape(m, k)
            difficulty = x[m*k:m*k+u]
            loadings = x[m*k+u:].reshape(u, k) if k > 1 else prior
            return theta, difficulty, loadings

        def binomial(x):
            theta, difficulty, loadings = unpack(x)
            z = (theta[mi] * loadings[ii]).sum(axis=1) - difficulty[ii]
            loss = (n * np.logaddexp(0, z) - correct * z).sum()
            loss += penalty / 2 * (np.square(theta).sum() + np.square(difficulty).sum())
            residual = n * expit(z) - correct
            gt = penalty * theta.copy()
            gb = penalty * difficulty.copy()
            np.add.at(gt, mi, residual[:, None] * loadings[ii])
            np.add.at(gb, ii, -residual)
            gradients = [gt.ravel(), gb]
            if k > 1:
                delta = loadings - prior
                loss += penalty / 2 * np.square(delta).sum()
                ga = penalty * delta
                np.add.at(ga, ii, residual[:, None] * theta[mi])
                gradients.append(ga.ravel())
            return loss, np.concatenate(gradients)

        self.theta, self.difficulty, self.loadings = unpack(_solve(binomial, initial))

        def poisson(x):
            eta, gamma = x[:m], x[m:]
            z = gamma[ii] - eta[mi]
            # A box constraint is unnecessary: this smooth continuation prevents exp overflow
            # during line search and agrees exactly with exp over the useful fitting range.
            clipped = np.minimum(z, 30)
            rate = np.exp(clipped)
            excess = np.maximum(z - 30, 0)
            mean = n * rate * (1 + excess + 0.5 * excess**2)
            derivative = n * rate * (1 + excess)
            loss = (mean - inserts * z).sum() + penalty / 2 * np.square(x).sum()
            residual = derivative - inserts
            grad = penalty * x.copy()
            np.add.at(grad, mi, -residual)
            np.add.at(grad, m + ii, residual)
            return loss, grad

        insertion_initial = np.zeros(m + u)
        insertion_initial[m:] = np.log((inserts.sum() + 0.5) / (n.sum() + 1))
        insertion_fit = _solve(poisson, insertion_initial)
        self.eta, self.gamma = insertion_fit[:m], insertion_fit[m:]
        return self

    def ability(self, source: pd.DataFrame) -> np.ndarray:
        """Estimate a held-out model's [theta..., eta] from its source counts."""
        index = np.array([self.items[key] for key in item_keys(source)])
        n = source.n_ref.to_numpy(dtype=float)
        correct = n - source["sub"].to_numpy() - source["del"].to_numpy()
        inserts = source["ins"].to_numpy(dtype=float)
        a, b, g = self.loadings[index], self.difficulty[index], self.gamma[index]
        penalty = self.regularization

        def objective(x):
            theta, eta = x[:-1], x[-1]
            z = a @ theta - b
            insertion_z = g - eta
            clipped = np.minimum(insertion_z, 30)
            excess = np.maximum(insertion_z - 30, 0)
            rate = np.exp(clipped)
            mean = n * rate * (1 + excess + 0.5 * excess**2)
            derivative = n * rate * (1 + excess)
            loss = (n * np.logaddexp(0, z) - correct * z + mean - inserts * insertion_z).sum()
            loss += penalty / 2 * np.square(x).sum()
            gradient = np.r_[a.T @ (n * expit(z) - correct), -(derivative - inserts).sum()]
            return loss, gradient + penalty * x

        return _solve(objective, np.zeros(self.dimensions + 1))

    def expected_rates(self, target_items: pd.DataFrame, ability) -> tuple[np.ndarray, np.ndarray]:
        """Per-utterance expected (sub+del, ins) rates for an ability; uses item ids only."""
        index = np.array([self.items[key] for key in item_keys(target_items)])
        p_correct = expit(self.loadings[index] @ ability[:-1] - self.difficulty[index])
        insertion_rate = np.exp(np.clip(self.gamma[index] - ability[-1], -100, 30))
        return 1 - p_correct, insertion_rate

    def predict(self, source: pd.DataFrame, target_items: pd.DataFrame) -> tuple[float, list[float]]:
        """Predict target WER for a held-out model; target has item ids and n_ref only."""
        fitted = self.ability(source)
        target_n = target_items.n_ref.to_numpy(dtype=float)
        error_rate, insertion_rate = self.expected_rates(target_items, fitted)
        prediction = float(np.sum(target_n * (error_rate + insertion_rate)) / target_n.sum())
        return prediction, fitted.tolist()
