"""Evaluate discrimination-only IRT under the protocol in docs/experiment_plan.md."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations

import pandas as pd

from wercal.eval.extras import absolute_error, holm, name, paired_comparison
from wercal.irt.discrimination import DiscriminationIRT

NEW = "irt1d_a"
BASELINES = ("irt1d", "irt2d", "ratio")
# label: (seed offset, ridge on a_i - 1). Dev-only diagnostics; the primary model is (0, None).
DIAGNOSTICS = {"seed1": (1, None), "seed2": (2, None), "seed3": (3, None), "seed4": (4, None),
               "ridge0.1": (0, 0.1), "ridge1.0": (0, 1.0)}

_STATE = None


def _start(data, diagnostics):
    global _STATE
    _STATE = data, diagnostics


def fit_new(data, refs, domains, offset=0, ridge=None):
    reference = pd.concat([data.rows[(data.rows.model == m) & (data.rows.dataset == d[0]) & (data.rows.split == d[1])]
                           for m in refs for d in domains], ignore_index=True)
    return DiscriminationIRT(1, data.regularization, data.seed + offset, ridge).fit(reference)


def fold(task):
    heldout, pair = task
    data, diagnostics = _STATE
    refs = [m for m in data.models if m != heldout]
    fits = {NEW: fit_new(data, refs, pair), "irt1d": data.fit(refs, pair, 1), "irt2d": data.fit(refs, pair, 2)}
    if diagnostics:
        fits.update({f"{NEW}:{k}": fit_new(data, refs, pair, *v) for k, v in DIAGNOSTICS.items()})
    result = []
    for source, target in permutations(pair, 2):
        predicted = {"ratio": data.score(heldout, source, "wer") / data.scores(refs, source, "wer").mean()
                     * data.scores(refs, target, "wer").mean()}
        predicted.update({k: fit.predict(data.table[heldout, source], data.items(target))[0]
                          for k, fit in fits.items()})
        actual = data.score(heldout, target, "wer")
        result += [{"model": heldout, "source": name(source), "target": name(target), "method": k,
                    "predicted": v, "actual": actual} for k, v in predicted.items()]
    items = pd.DataFrame(list(fits[NEW].items), columns=["dataset", "split", "utt_id"])
    items["a"] = fits[NEW].loadings[:, 0][list(fits[NEW].items.values())]
    lengths = data.rows[data.rows.model == refs[0]][["dataset", "split", "utt_id", "n_ref"]]
    return result, items.merge(lengths).assign(heldout=heldout, pair="+".join(map(name, pair)))


def evaluate(data, diagnostics, jobs=1):
    tasks = [(model, pair) for model in data.models for pair in combinations(data.domains, 2)]
    with ProcessPoolExecutor(max_workers=jobs, initializer=_start, initargs=(data, diagnostics)) as executor:
        results = list(executor.map(fold, tasks))
    return pd.DataFrame(sum((r[0] for r in results), [])), pd.concat([r[1] for r in results], ignore_index=True)


def summarize(predictions):
    frame = absolute_error(predictions)
    summary = frame.groupby("method").error_pp.agg(mae_pp="mean", median_pp="median", n="count").reset_index()
    per_model = frame.pivot_table(index="model", columns="method", values="error_pp")
    comparisons = pd.DataFrame([{"method": NEW, "baseline": b, **paired_comparison(per_model[b] - per_model[NEW])}
                                for b in BASELINES])
    comparisons["p_holm"] = holm(comparisons.p_signflip)
    return summary, comparisons


def discrimination_summary(items):
    a = items.a
    return {"n": len(a), "mean": float(a.mean()), "sd": float(a.std(ddof=0)),
            "share_negative": float((a < 0).mean()),
            "quantiles": {str(q): float(a.quantile(q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
            "spearman_with_n_ref": float(a.rank().corr(items.n_ref.rank()))}
