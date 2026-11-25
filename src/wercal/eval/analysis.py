"""Descriptive analyses that use every model at once (no held-out prediction).

1. Score consistency: does a model's ratio-adjusted score C_{m,d} = W_{m,d} / mean_{r != m} W_{r,d}
   stay similar across domains? (Proposal, Section 4.2.)
2. Latent dimensions: fit 1D and 2D count IRT on all models and domains, export model
   abilities and per-domain item summaries, and correlate abilities with simple
   robustness proxies (log WER ratio of a harder condition to its easier pair).
   2D axes can rotate or reflect, so correlations are descriptive, never labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wercal.eval.cross_dataset import validate_responses
from wercal.irt.counts import CountIRT

# (harder domain, easier domain): acoustic condition changes with the content held as fixed as possible.
CONDITION_PAIRS = {
    "other_vs_clean": ("librispeech/dev-other", "librispeech/dev-clean"),
    "sdm_vs_ihm": ("ami_sdm/dev", "ami_ihm/dev"),
    "test_other_vs_clean": ("librispeech/test-other", "librispeech/test-clean"),
    "test_sdm_vs_ihm": ("ami_sdm/test", "ami_ihm/test"),
}


def domain_wer(rows: pd.DataFrame) -> pd.DataFrame:
    totals = rows.assign(domain=rows.dataset + "/" + rows.split).groupby(["model", "domain"])[
        ["n_ref", "sub", "del", "ins"]].sum()
    return (totals[["sub", "del", "ins"]].sum(axis=1) / totals.n_ref).unstack("domain")


def score_consistency(wer: pd.DataFrame) -> pd.DataFrame:
    scores = {}
    for model in wer.index:
        refs = wer.drop(index=model).mean()
        scores[model] = wer.loc[model] / refs
    scores = pd.DataFrame(scores).T
    summary = pd.DataFrame({
        "mean_score": scores.mean(axis=1),
        "sd_score": scores.std(axis=1, ddof=0),
        "max_over_min": scores.max(axis=1) / scores.min(axis=1),
    })
    return scores.add_prefix("score:").join(summary).rename_axis("model").reset_index()


def robustness_proxies(wer: pd.DataFrame) -> pd.DataFrame:
    proxies = {name: np.log(wer[hard] / wer[easy]) for name, (hard, easy) in CONDITION_PAIRS.items()
               if hard in wer and easy in wer}
    return pd.DataFrame(proxies, index=wer.index)


def latent_dimensions(rows: pd.DataFrame, regularization: float, seed: int):
    abilities, items = [], []
    for dimensions in (1, 2):
        fit = CountIRT(dimensions, regularization, seed).fit(rows)
        models = sorted(rows.model.unique())
        for i, model in enumerate(models):
            record = {"dimensions": dimensions, "model": model, "insertion_eta": fit.eta[i]}
            record.update({f"theta{k + 1}": fit.theta[i, k] for k in range(dimensions)})
            abilities.append(record)
        keys = sorted(fit.items, key=fit.items.get)
        frame = pd.DataFrame(keys, columns=["dataset", "split", "utt_id"])
        frame["domain"] = frame.dataset + "/" + frame.split
        frame["difficulty"] = fit.difficulty
        frame["insertion_gamma"] = fit.gamma
        for k in range(dimensions):
            frame[f"loading{k + 1}"] = fit.loadings[:, k] if dimensions > 1 else 1.0
        summary = frame.drop(columns=["dataset", "split", "utt_id"]).groupby("domain").agg(["mean", "std"])
        summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
        items.append(summary.reset_index().assign(dimensions=dimensions))
    return pd.DataFrame(abilities), pd.concat(items, ignore_index=True)


def ability_proxy_correlations(abilities: pd.DataFrame, proxies: pd.DataFrame) -> pd.DataFrame:
    result = []
    for dimensions, group in abilities.groupby("dimensions"):
        group = group.set_index("model").loc[proxies.index]
        for axis in [c for c in group if c.startswith("theta")] + ["insertion_eta"]:
            for proxy in proxies:
                values = pd.concat([group[axis], proxies[proxy]], axis=1).dropna()
                if len(values) >= 3:
                    rho = values.rank().corr().iloc[0, 1]
                    result.append({"dimensions": dimensions, "axis": axis, "proxy": proxy,
                                   "spearman": rho, "n_models": len(values)})
    return pd.DataFrame(result)


def analyze(rows: pd.DataFrame, regularization: float = 1.0, seed: int = 0) -> dict[str, pd.DataFrame]:
    validate_responses(rows)
    wer = domain_wer(rows)
    abilities, items = latent_dimensions(rows, regularization, seed)
    proxies = robustness_proxies(wer)
    return {
        "score_consistency": score_consistency(wer),
        "robustness_proxies": proxies.rename_axis("model").reset_index(),
        "irt_abilities": abilities,
        "irt_items_by_domain": items,
        "ability_proxy_correlations": ability_proxy_correlations(abilities, proxies),
    }
