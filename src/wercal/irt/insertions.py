"""Candidate insertion models (post hoc); see docs/experiment_plan.md for the selection protocol.

All functions take reference insertion counts as a models x items matrix, where the items are the
source and target utterances. They never receive the held-out model's target counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, gammaln

from wercal.irt.counts import _solve

# Order matters: ties in selection go to the earlier candidate.
CANDIDATES = ("poisson", "poisson_dom", "nb", "nb_dom", "cap_refmean", "cap_events", "ratio_ins")


@dataclass
class LogLinear:
    """log mean = log n + gamma_item - eta_model, with Poisson or shared-dispersion NB counts.

    Ridge on eta and on gamma, shrunk to 0 or to an unpenalized per-domain mean.
    """
    negative_binomial: bool = False
    domain_means: bool = False
    regularization: float = 0.3

    def _loss(self, y, log_n, z, log_size):
        """Negative log likelihood, its derivative in z and its derivative in log_size."""
        mean = np.exp(np.minimum(z + log_n, 30))
        # Linear continuation beyond the clip keeps the gradient consistent.
        excess = np.maximum(z + log_n - 30, 0)
        if not self.negative_binomial:
            mean_total = mean * (1 + excess + 0.5 * excess ** 2)
            return (mean_total - y * z).sum(), mean * (1 + excess) - y, 0.0
        size = np.exp(log_size)
        log_mean = z + log_n
        log_total = np.logaddexp(log_mean, log_size)
        loss = -(gammaln(y + size) - gammaln(size) + size * (log_size - log_total) + y * (log_mean - log_total))
        share = np.exp(log_mean - log_total)
        d_size = -size * (digamma(y + size) - digamma(size) + log_size - log_total
                          + 1 - (y + size) * np.exp(-log_total))
        return loss.sum(), (y + size) * share - y, d_size.sum()

    def fit(self, y, n, domain):
        m, u = y.shape
        self.domain = domain
        d = int(domain.max()) + 1
        log_n, penalty = np.log(n)[None, :], self.regularization
        start = np.log((y.sum() + 0.5) / (m * n.sum() + 1))

        def unpack(x):
            eta, gamma = x[:m], x[m:m+u]
            centers = x[m+u:m+u+d] if self.domain_means else np.zeros(d)
            return eta, gamma, centers, x[-1] if self.negative_binomial else 0.0

        def objective(x):
            eta, gamma, centers, log_size = unpack(x)
            loss, dz, d_size = self._loss(y, log_n, gamma[None, :] - eta[:, None], log_size)
            deviation = gamma - centers[domain]
            loss += penalty / 2 * (eta @ eta + deviation @ deviation)
            gradients = [penalty * eta - dz.sum(axis=1), penalty * deviation + dz.sum(axis=0)]
            if self.domain_means:
                gradients.append(-penalty * np.bincount(domain, deviation, minlength=d))
            if self.negative_binomial:
                loss += penalty / 2 * log_size ** 2
                gradients.append(np.array([d_size + penalty * log_size]))
            return loss, np.concatenate(gradients)

        size = m + u + (d if self.domain_means else 0) + int(self.negative_binomial)
        initial = np.zeros(size)
        initial[m:m+u+(d if self.domain_means else 0)] = start
        self.objective = objective
        self.eta, self.gamma, self.centers, self.log_size = unpack(_solve(objective, initial))
        return self

    def heldout_eta(self, y, n, items):
        def objective(x):
            loss, dz, _ = self._loss(y, np.log(n), self.gamma[items] - x[0], self.log_size)
            return loss + self.regularization / 2 * x[0] ** 2, np.array([-dz.sum() + self.regularization * x[0]])
        return _solve(objective, np.zeros(1))[0]

    def rate(self, n, items, eta):
        """Expected insertions per reference word over the given items."""
        return float((n * np.exp(np.clip(self.gamma[items] - eta, -100, 30))).sum() / n.sum())


def loglinear(name, regularization):
    return LogLinear(name.startswith("nb"), name.endswith("_dom"), regularization)


def predict_insertions(name, reference, n, domain, source_counts, source, target, regularization, cache=None):
    """Expected target insertion rate. `source`/`target` index items; domain labels items 0, 1, ..."""
    cache = {} if cache is None else cache
    source_n, target_n = n[source], n[target]
    if name == "ratio_ins":
        ref_source = (reference[:, source].sum(axis=1) / source_n.sum()).mean()
        ref_target = (reference[:, target].sum(axis=1) / target_n.sum()).mean()
        return ref_target if ref_source == 0 else source_counts.sum() / source_n.sum() / ref_source * ref_target
    capped = name in ("cap_refmean", "cap_events")
    key = "cap" if capped else name
    if key not in cache:
        model = LogLinear(regularization=regularization) if capped else loglinear(name, regularization)
        cache[key] = model.fit(np.minimum(reference, n) if capped else reference, n, domain)
    model = cache[key]
    eta = model.heldout_eta(np.minimum(source_counts, source_n) if capped else source_counts, source_n, source)
    rate = model.rate(target_n, target, eta)
    if capped:
        excess = (np.maximum(reference[:, target] - target_n, 0).sum(axis=1) / target_n.sum()).mean()
        if name == "cap_events":
            events = (source_counts > source_n).sum()
            reference_events = (reference[:, source] > source_n).sum(axis=1).mean()
            excess *= (events + 1) / (reference_events + 1)
        rate += excess
    return float(rate)
