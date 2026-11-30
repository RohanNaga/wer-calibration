"""Recompute the cross-corpus run with separate code: simple methods, statistics, IRT refits and grouped intervals.

    python scripts/checks/cross_corpus.py test --jobs 6      (about 5 minutes; dev works too)

The IRT refits use their own objective, starting points and optimizer settings, and cover a fixed subset of folds. The
2D offset models are compared best-of-8-starts against best-of-8-starts (results/diagnostics/), because a single start
can stop at a worse optimum; differences from the scored seed-0 predictions are printed as well.
"""

import argparse
import itertools
import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from common import RESULTS, corpus, counts, sign_flip, table

FORMS = {"irt1d_c": (1, 0), "irt2d_c": (2, 2), "irt2d_r": (2, 1)}  # (abilities, free loadings per item)
KEY = ["method", "model", "source", "target"]


def objective(x, C, N, dom, k, free, lam):
    m, u = C.shape
    D = dom.max() + 1
    theta, c, b = x[:m * k].reshape(m, k), x[m * k:m * k + D], x[m * k + D:m * k + D + u]
    L = np.zeros((k, u))
    L[0] = 1
    if free:
        L[k - free:] = x[m * k + D + u:].reshape(free, u)
    Z = theta @ L + c[dom] - b
    R = N * expit(Z) - C
    d = L.copy()
    d[0] -= 1
    f = (N * np.logaddexp(0, Z) - C * Z).sum()
    f += lam / 2 * ((theta ** 2).sum() + (b ** 2).sum() + (d[k - free:] ** 2).sum())
    col = R.sum(0)
    g = [(R @ L.T + lam * theta).ravel(), np.array([col[dom == j].sum() for j in range(D)]), lam * b - col]
    if free:
        g.append((theta.T @ R + lam * d)[k - free:].ravel())
    return f, np.concatenate(g)


def fit(C, N, dom, k, free, lam, starts):
    m, u = C.shape
    D = dom.max() + 1
    best = None
    for s in range(starts):
        x = np.random.default_rng(1000 + s).normal(0, .1, m * k + D + u + free * u)
        for j in range(D):
            x[m * k + j] = np.log((C[:, dom == j].sum() + 1) / ((N - C)[:, dom == j].sum() + 1))
        if free == k:
            x[m * k + D + u:m * k + D + 2 * u] += 1
        r = minimize(objective, x, (C, N, dom, k, free, lam), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=50000, maxfun=200000, ftol=1e-14, gtol=1e-7, maxcor=40))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def refit(task):
    """Independent predictions of one form for one held-out recognizer and domain pair, in both directions."""
    split, held, pair, form, lam = task
    k, free = FORMS[form]
    rows = counts(split)
    rows["domain"] = rows.dataset + "/" + rows.split
    rows = rows[rows.domain.isin(pair)]
    wide = {c: rows.pivot(index="model", columns=["domain", "utt_id"], values=c) for c in ("n_ref", "err", "ins")}
    refs = [m for m in wide["err"].index if m != held]
    N, E, I = (wide[c].loc[refs].to_numpy(float) for c in ("n_ref", "err", "ins"))
    n, e, i = (wide[c].loc[held].to_numpy(float) for c in ("n_ref", "err", "ins"))
    dom = np.array([pair.index(d) for d, _ in wide["err"].columns])
    m, u = N.shape

    def poisson(x):
        eta, g = x[:m], x[m:]
        z = g - eta[:, None]
        mu = N * np.exp(np.minimum(z, 30))
        return ((mu - I * z).sum() + .15 * (x ** 2).sum(),
                np.r_[-(mu - I).sum(1) + .3 * eta, (mu - I).sum(0) + .3 * g])

    start = np.r_[np.zeros(m), np.full(u, np.log((I.sum() + .5) / (N.sum() + 1)))]
    gamma = minimize(poisson, start, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=20000, ftol=1e-14, gtol=1e-8)).x[m:]
    x = fit(N - E, N, dom, k, free, lam, 8 if free else 1)
    c, b = x[m * k:m * k + 2], x[m * k + 2:m * k + 2 + u]
    L = np.zeros((k, u))
    L[0] = 1
    if free:
        L[k - free:] = x[m * k + 2 + u:].reshape(free, u)
    out = []
    for s in (0, 1):
        S, T = dom == s, dom == 1 - s

        def loss(t):
            z = t @ L[:, S] + c[s] - b[S]
            return (n[S] * np.logaddexp(0, z) - (n - e)[S] * z).sum() + lam / 2 * t @ t

        def ins_loss(v):
            return (n[S] * np.exp(gamma[S] - v[0]) - i[S] * (gamma[S] - v[0])).sum() + .15 * v[0] ** 2

        t = minimize(loss, np.zeros(k), method="BFGS", tol=1e-9).x
        eta = minimize(ins_loss, [0.], method="BFGS", tol=1e-10).x[0]
        value = (n[T] * (1 - expit(t @ L[:, T] + c[1 - s] - b[T]) + np.exp(gamma[T] - eta))).sum() / n[T].sum()
        out.append({"method": form, "model": held, "source": pair[s], "target": pair[1 - s], "check": value})
    return out


def group(domain, utt):
    """Speaker, talk or meeting series, written separately from src/wercal/eval/cross_corpus.py."""
    if domain.startswith("ami"):
        return utt.split("_")[1].rstrip("abcdefgh")
    return utt.split("-")[0] if domain.startswith("librispeech") else re.split(r"-[\d.]+-[\d.]+-<", utt)[0]


def check_simple(pred, W, models):
    worst = 0.0
    for r in pred[pred.method.isin(["raw", "refmean", "ratio"])].itertuples():
        refs = [m for m in models if m != r.model]
        ms, mt = np.mean([W[m, r.source] for m in refs]), np.mean([W[m, r.target] for m in refs])
        value = {"raw": W[r.model, r.source], "refmean": mt, "ratio": W[r.model, r.source] / ms * mt}[r.method]
        worst = max(worst, abs(value - r.predicted), abs(W[r.model, r.target] - r.actual))
    print(f"1. raw, refmean, ratio and actual WER: largest difference {100 * worst:.6f} pp")


def check_statistics(pred, comparisons):
    pred = pred.assign(e=100 * (pred.predicted - pred.actual).abs())
    wide = pred.pivot_table(index="model", columns="method", values="e")
    for r in comparisons.itertuples():
        x = (wide[r.baseline] - wide[r.method]).to_numpy()
        assert abs(x.mean() - r.gain_pp) < 1e-9 and abs(sign_flip(x) - r.p_signflip) < 1e-12
        assert (x > 0).sum() == r.models_better
    for name, block in comparisons.groupby("family"):
        p = block.p_signflip.sort_values()
        adjusted = np.maximum.accumulate([min(1, (len(p) - i) * v) for i, v in enumerate(p)])
        assert np.allclose(adjusted, block.p_holm.loc[p.index]), name
    print(f"2. {len(comparisons)} gains, exact p-values, counts and Holm p-values agree")


def check_refits(split, pred, models, domains, jobs):
    ridges = json.loads((RESULTS / "dev/cross_corpus/selection.json").read_text(encoding="utf-8"))["ridges"]
    pairs = [p for p in itertools.combinations(domains, 2) if corpus(p[0]) != corpus(p[1])][::2]
    tasks = [(split, models[h], p, f, ridges[f]) for f in FORMS for h in (0, 4, 7) for p in pairs]
    with ProcessPoolExecutor(jobs) as executor:
        mine = pd.DataFrame(sum(executor.map(refit, tasks), []))
    starts = table(f"diagnostics/optimizer_starts_{split}.csv").rename(columns={"form": "method"})
    best = starts.loc[starts.groupby(KEY).objective.idxmin(), KEY + ["predicted"]]
    mine = mine.merge(pred[KEY + ["predicted"]], on=KEY, validate="one_to_one")
    mine = mine.merge(best.rename(columns={"predicted": "best"}), on=KEY, how="left")
    mine["best"] = mine.best.fillna(mine.predicted)  # irt1d_c is convex: one optimum
    mine["seed0_pp"] = 100 * (mine.check - mine.predicted).abs()
    mine["best_pp"] = 100 * (mine.check - mine.best).abs()
    print("3. IRT refits with separate code, largest difference (pp):")
    summary = mine.groupby("method").agg(n=("check", "size"), best_vs_best=("best_pp", "max"),
                                         against_seed0=("seed0_pp", "max"),
                                         n_seed0_over_0_05=("seed0_pp", lambda v: (v > .05).sum()))
    print(summary.round(4).to_string())


def check_grouped(rows, models, domains):
    stats = {}
    for d in domains:
        part = rows[rows.domain == d].copy()
        part["g"] = [group(d, u) for u in part.utt_id]
        part["e"] = part.err + part.ins
        a = part.groupby(["g", "model"])[["e", "n_ref"]].sum().unstack()
        stats[d] = a["e"][models].to_numpy(float), a["n_ref"][models].to_numpy(float)
    print("4. grouped intervals with another random stream; groups:", {d: len(v[0]) for d, v in stats.items()})
    rng, gains = np.random.default_rng(12345), []
    directed = [(s, t) for s, t in itertools.permutations(domains, 2) if corpus(s) != corpus(t)]
    series = len(stats["ami_ihm/test"][0])
    for _ in range(2000):
        ami, w = rng.integers(0, series, series), {}
        for d, (e, n) in stats.items():
            i = ami if d.startswith("ami") else rng.integers(0, len(e), len(e))
            w[d] = e[i].sum(0) / n[i].sum(0)
        error = np.zeros(3)
        for j in range(len(models)):
            k = [q for q in range(len(models)) if q != j]
            for s, t in directed:
                mt = w[t][k].mean()
                for a, v in enumerate((w[s][j], mt, w[s][j] / w[s][k].mean() * mt)):
                    error[a] += 100 * abs(v - w[t][j]) / len(directed) / len(models)
        gains.append((error[0] - error[2], error[1] - error[2]))
    saved = table("test/cross_corpus/grouped_intervals.csv")
    saved = saved[saved.draws == 2000].set_index("baseline")
    for j, baseline in enumerate(("raw", "refmean")):
        low, high = np.percentile(np.array(gains)[:, j], [2.5, 97.5])
        print(f"   ratio vs {baseline}: [{low:.2f}, {high:.2f}], saved "
              f"[{saved.fixed_low[baseline]:.2f}, {saved.fixed_high[baseline]:.2f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    rows = counts(args.split)
    rows["domain"] = rows.dataset + "/" + rows.split
    models, domains = sorted(rows.model.unique()), sorted(rows.domain.unique())
    pred = table(f"{args.split}/cross_corpus/predictions.csv")
    agg = rows.groupby(["model", "domain"])[["err", "ins", "n_ref"]].sum()
    check_simple(pred, (agg.err + agg.ins) / agg.n_ref, models)
    check_statistics(pred, table(f"{args.split}/cross_corpus/comparisons.csv"))
    check_refits(args.split, pred, models, domains, args.jobs)
    if args.split == "test":
        check_grouped(rows, models, domains)


if __name__ == "__main__":
    main()
