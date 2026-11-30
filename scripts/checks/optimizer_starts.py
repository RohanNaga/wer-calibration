"""Summarize how far predictions move between 8 optimizer starts (results/diagnostics/), or refit them with --refit.

    python scripts/checks/optimizer_starts.py
    python scripts/checks/optimizer_starts.py --refit test --jobs 8      (about 10 minutes; prints, saves nothing)
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import RESULTS, counts, table

KEY = ["model", "source", "target"]
_DATA = None


def start(split, report_pool):
    global _DATA
    from wercal.eval import cross_corpus as cc
    from wercal.eval import extras
    rows = counts(split).drop(columns="err")
    if report_pool:
        rows = rows[rows.model.isin(cc.REPORT_POOL) & (rows.dataset != "ami_sdm")]
    ridges = json.loads((RESULTS / "dev/cross_corpus/selection.json").read_text(encoding="utf-8"))["ridges"]
    _DATA = extras.Data(rows, 0.3, 0), ridges


def objective(fit, reference, strength):
    """Penalized correctness loss of a fitted model."""
    items = list(zip(reference.dataset, reference.split, reference.utt_id))
    ii = np.array([fit.items[q] for q in items])
    models = {m: i for i, m in enumerate(sorted(reference.model.unique()))}
    mi = reference.model.map(models).to_numpy()
    n = reference.n_ref.to_numpy(float)
    correct = n - reference["sub"].to_numpy() - reference["del"].to_numpy()
    z = (fit.theta[mi] * fit.loadings[ii]).sum(1) - fit.difficulty[ii]
    b = fit.difficulty
    if hasattr(fit, "offset"):
        domains = sorted({q[:2] for q in fit.items})
        b = b + fit.offset[np.array([domains.index(q[:2]) for q in fit.items])]
    delta = fit.loadings - np.array([1, 0])
    return ((n * np.logaddexp(0, z) - correct * z).sum()
            + strength / 2 * ((fit.theta ** 2).sum() + (b ** 2).sum() + (delta ** 2).sum()))


def task(arguments):
    from wercal.irt.counts import CountIRT
    from wercal.irt.offset import OffsetIRT
    held, pair, form, seed = arguments
    data, ridges = _DATA
    reference = pd.concat([data.table[m, d] for m in data.models if m != held for d in pair], ignore_index=True)
    strength = ridges.get(form, 0.3)
    model = CountIRT(2, 0.3, seed) if form == "irt2d" else OffsetIRT(1, 0.3, seed, form, strength)
    fit = model.fit(reference)
    value = objective(fit, reference, strength)
    return [{"form": form, "seed": seed, "model": held, "source": "/".join(s), "target": "/".join(t),
             "objective": value, "predicted": fit.predict(data.table[held, s], data.items(t))[0],
             "actual": data.score(held, t, "wer")} for s, t in itertools.permutations(pair)]


def summarize(label, frame):
    frame = frame.assign(e=100 * (frame.predicted - frame.actual).abs())
    print(f"\n== {label}")
    for form, g in frame.groupby("form"):
        by_seed = g.groupby("seed").e.mean()
        best = g.loc[g.groupby(KEY).objective.idxmin()]
        spread = g.groupby(KEY).predicted.agg(lambda v: v.max() - v.min())
        print(f"{form}: MAE over starts {by_seed.min():.2f} to {by_seed.max():.2f} (seed 0 {by_seed[0]:.2f}, "
              f"lowest objective {best.e.mean():.2f}); predictions moving > 0.5 pp: {(spread > .005).sum()} of "
              f"{len(spread)}, largest move {100 * spread.max():.1f} pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refit", choices=["dev", "test"])
    parser.add_argument("--report-pool", action="store_true", help="refit on the report-like pool of 5 recognizers")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not args.refit:
        for label in ("dev", "test", "test_report_pool"):
            summarize(label, table(f"diagnostics/optimizer_starts_{label}.csv"))
        return
    from wercal.eval import cross_corpus as cc
    start(args.refit, args.report_pool)
    data, _ = _DATA
    tasks = [(m, p, f, s) for f in ("irt2d", "irt2d_c", "irt2d_r") for m in data.models
             for p in cc.pairs(data.domains) for s in range(8)]
    with ProcessPoolExecutor(args.jobs, initializer=start, initargs=(args.refit, args.report_pool)) as executor:
        summarize(args.refit, pd.DataFrame(sum(executor.map(task, tasks, chunksize=2), [])))


if __name__ == "__main__":
    main()
