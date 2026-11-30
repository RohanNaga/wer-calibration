"""Evaluate candidate insertion models under the dev-selection protocol in docs/experiment_plan.md."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations

import numpy as np
import pandas as pd

from wercal.eval.extras import Data, absolute_error, name, paired_comparison
from wercal.irt.insertions import CANDIDATES, predict_insertions

_STATE = None


def _start(data, candidates):
    global _STATE
    _STATE = data, candidates


def fold(task):
    heldout, pair = task
    data, candidates = _STATE
    refs = [m for m in data.models if m != heldout]
    frames = [data.counts[refs[0], d] for d in pair]
    n = np.concatenate([f[:, 2] for f in frames])
    reference = np.array([np.concatenate([data.counts[m, d][:, 1] for d in pair]) for m in refs])
    domain = np.repeat([0, 1], [len(f) for f in frames])
    position = {d: np.flatnonzero(domain == i) for i, d in enumerate(pair)}
    fits = {f"irt{k}d": data.fit(refs, pair, k) for k in (1, 2)}
    cache, result = {}, []
    for source, target in permutations(pair, 2):
        target_n = data.counts[heldout, target][:, 2]
        errors = {}
        for method, fit in fits.items():
            rates, _ = fit.expected_rates(data.items(target), fit.ability(data.table[heldout, source]))
            errors[method] = float((rates * target_n).sum() / target_n.sum())
        total = data.counts[heldout, target].sum(axis=0)
        for candidate in candidates:
            insertions = predict_insertions(candidate, reference, n, domain, data.counts[heldout, source][:, 1],
                                            position[source], position[target], data.regularization, cache)
            result += [{"model": heldout, "source": name(source), "target": name(target), "method": method,
                        "candidate": candidate, "predicted_ins": insertions, "actual_ins": total[1] / total[2],
                        "predicted": errors[method] + insertions, "actual": (total[0] + total[1]) / total[2]}
                       for method in fits]
    return result


def evaluate_candidates(data, candidates, jobs=1):
    tasks = [(model, pair) for model in data.models for pair in combinations(data.domains, 2)]
    with ProcessPoolExecutor(max_workers=jobs, initializer=_start, initargs=(data, candidates)) as executor:
        return pd.DataFrame(sum(executor.map(fold, tasks), []))


def summarize(predictions):
    frame = absolute_error(predictions)
    frame["ins_error_pp"] = 100 * (frame.predicted_ins - frame.actual_ins).abs()
    frame["ins_bias_pp"] = 100 * (frame.predicted_ins - frame.actual_ins)
    summary = frame.groupby(["method", "candidate"]).agg(
        mae_pp=("error_pp", "mean"), median_pp=("error_pp", "median"), ins_mae_pp=("ins_error_pp", "mean"),
        ins_bias_pp=("ins_bias_pp", "mean"), n=("error_pp", "count")).reset_index()
    per_model = frame.groupby(["method", "candidate", "model"]).error_pp.mean()
    comparisons = [{"method": method, "candidate": candidate,
                    **paired_comparison(per_model[method, "poisson"] - per_model[method, candidate])}
                   for method, candidate in summary[["method", "candidate"]].itertuples(index=False)
                   if candidate != "poisson"]
    return summary, pd.DataFrame(comparisons)


def select(predictions, method="irt2d"):
    """Lowest mean error; also the error of choosing each model's candidate from the other models."""
    frame = absolute_error(predictions[predictions.method == method])
    per_model = frame.pivot_table(index="model", columns="candidate", values="error_pp")
    per_model = per_model[[c for c in CANDIDATES if c in per_model]]
    chosen = per_model.mean().idxmin()
    nested = {m: per_model.drop(index=m).mean().idxmin() for m in per_model.index}
    nested_error = pd.Series({m: per_model.at[m, c] for m, c in nested.items()})
    return chosen, {"selected": chosen, "mae_pp": per_model.mean().to_dict(), "nested_choice": nested,
                    "nested_mae_pp": float(nested_error.mean()),
                    "nested_vs_poisson": {k: float(v) for k, v in
                                          paired_comparison(per_model["poisson"] - nested_error).items()}}
