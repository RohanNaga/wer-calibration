"""Post hoc CPU analyses on saved responses; nothing here feeds back into the frozen evaluation.

Every prediction keeps the sealed-target rule of cross_dataset.evaluate: a held-out model's
target counts are used only as the truth. An IRT fit depends only on the reference subset and the
domain pair, so all subsets of 2 to M-1 reference models are enumerated and shared between folds.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations, permutations, product

import numpy as np
import pandas as pd
from scipy.special import expit

from wercal.eval.cross_dataset import KEYS, validate_responses
from wercal.irt.counts import CountIRT, item_keys

METHODS = ["raw", "refmean", "ratio", "loglog", "irt1d", "irt2d"]
METRICS = ["wer", "mer"]
SOURCE_SIZES = (10, 25, 50, 100, 200)
SOURCE_REPS = 50
MULTI_REPS = 20
SEEDS = (1, 2, 3, 4)
LENGTH_BINS = ((1, 2), (3, 5), (6, 10), (11, 10**9))


def metric_value(errors, insertions, n_ref, metric):
    """errors = sub+del. WER = (errors+ins)/n_ref; MER = (errors+ins)/(n_ref+ins), never above 1."""
    return (errors + insertions) / (n_ref + (insertions if metric == "mer" else 0))


def simple_predictions(source: float, ref_source, ref_target, floor: float = 0.0) -> dict[str, float]:
    """Predictions that use only aggregate error rates. `floor` guards log(0) on tiny samples."""
    ref_source, ref_target = np.asarray(ref_source, float), np.asarray(ref_target, float)
    mean_source, mean_target = ref_source.mean(), ref_target.mean()
    x, y = np.log(np.maximum(ref_source, floor)), np.log(ref_target)
    centered = x - x.mean()
    spread = centered @ centered
    # Identical reference scores carry no slope information: fall back to the geometric mean.
    slope = centered @ y / spread if spread > 1e-12 else 0.0
    log_source = np.log(max(source, floor))
    return {
        "raw": source,
        "refmean": mean_target,
        "ratio": source / mean_source * mean_target if mean_source > 0 else mean_target,
        "loglog": float(np.exp(y.mean() + slope * (log_source - x.mean()))),
    }


@dataclass
class Data:
    """Response table indexed for repeated fitting; picklable for worker processes."""
    rows: pd.DataFrame
    regularization: float
    seed: int

    def __post_init__(self):
        validate_responses(self.rows)
        self.models = sorted(self.rows.model.unique())
        self.domains = sorted(set(zip(self.rows.dataset, self.rows.split)))
        self.table = {}
        for (model, ds, split), group in self.rows.groupby(["model", "dataset", "split"]):
            group = group.sort_values("utt_id").reset_index(drop=True)
            group["err"] = group["sub"] + group["del"]
            self.table[model, (ds, split)] = group
        # (err, ins, n_ref) arrays with the same utterance order for every model
        self.counts = {key: frame[["err", "ins", "n_ref"]].to_numpy(float) for key, frame in self.table.items()}

    def items(self, domain):
        return self.table[self.models[0], domain][KEYS + ["n_ref"]]

    def score(self, model, domain, metric, index=slice(None)):
        return metric_value(*self.counts[model, domain][index].sum(axis=0), metric)

    def scores(self, models, domain, metric, index=slice(None)):
        return np.array([self.score(m, domain, metric, index) for m in models])

    def fit(self, refs, domains, dimensions, seed=None):
        # Reference rows in the original within-domain order, as in cross_dataset.evaluate.
        reference = pd.concat([self.rows[(self.rows.model == m) & (self.rows.dataset == d[0]) & (self.rows.split == d[1])]
                               for m in refs for d in domains], ignore_index=True)
        return CountIRT(dimensions, self.regularization, self.seed if seed is None else seed).fit(reference)

    def sample(self, domain, rep):
        """A random utterance order; taking prefixes gives nested source samples shared by all models."""
        rng = np.random.default_rng([self.seed, rep, self.domains.index(domain)])
        return rng.permutation(len(self.items(domain)))


def irt_metrics(data, fit, ability, target):
    n = data.counts[data.models[0], target][:, 2]
    errors, insertions = fit.expected_rates(data.items(target), ability)
    totals = (errors * n).sum(), (insertions * n).sum(), n.sum()
    return {metric: metric_value(*totals, metric) for metric in METRICS}


def name(domain):
    return "/".join(domain)


def unpaired(sources, target):
    """Drop sources that share the target's utterances: AMI IHM and SDM sample the same segments."""
    ami = ("ami_ihm", "ami_sdm")
    return [d for d in sources if not (d[0] in ami and target[0] in ami)]


# --- worker tasks -----------------------------------------------------------------------------

_DATA: Data | None = None


def _start(data):
    global _DATA
    _DATA = data


def pool_task(task):
    """Fit one reference subset on one domain pair; predict every model outside the subset."""
    refs, pair = task
    data, predictions, sizes, parts, seeds = _DATA, [], [], [], []
    outside = [m for m in data.models if m not in refs]
    full = len(outside) == 1
    for dimensions, method in ((1, "irt1d"), (2, "irt2d")):
        fit = data.fit(refs, pair, dimensions)
        for heldout, (source, target) in product(outside, permutations(pair, 2)):
            base = {"model": heldout, "source": name(source), "target": name(target)}
            frame = data.table[heldout, source]
            ability = fit.ability(frame)
            for metric, value in irt_metrics(data, fit, ability, target).items():
                predictions.append({**base, "n_refs": len(refs), "refs": "|".join(refs), "metric": metric,
                                    "method": method, "predicted": value,
                                    "actual": data.score(heldout, target, metric)})
            if not full:
                continue
            for rep in range(SOURCE_REPS):
                order = data.sample(source, rep)
                for size in SOURCE_SIZES:
                    if size < len(order):
                        short = fit.ability(frame.iloc[order[:size]])
                        sizes.append({**base, "method": method, "n_source": size, "rep": rep,
                                      "predicted": irt_metrics(data, fit, short, target)["wer"],
                                      "actual": data.score(heldout, target, "wer")})
            errors, insertions = fit.expected_rates(data.items(target), ability)
            n = data.counts[heldout, target][:, 2]
            parts += breakdown(data, base, method, errors * n, insertions * n, heldout, target)
        if full and dimensions == 2:
            for seed in SEEDS:
                refit = data.fit(refs, pair, 2, seed)
                for source, target in permutations(pair, 2):
                    ability = refit.ability(data.table[outside[0], source])
                    seeds.append({"model": outside[0], "source": name(source), "target": name(target), "seed": seed,
                                  "predicted": irt_metrics(data, refit, ability, target)["wer"],
                                  "actual": data.score(outside[0], target, "wer")})
    return predictions, sizes, parts, seeds


def breakdown(data, base, method, errors, insertions, heldout, target):
    """Predicted and actual contributions to target WER by reference length and error type."""
    counts = data.counts[heldout, target]
    n, total, result = counts[:, 2], counts[:, 2].sum(), []
    for low, high in LENGTH_BINS:
        mask = (n >= low) & (n <= high)
        for kind, predicted, actual in (("sub+del", errors, counts[:, 0]), ("ins", insertions, counts[:, 1])):
            result.append({**base, "method": method, "length": f"{low}+" if high > 1000 else f"{low}-{high}",
                           "kind": kind, "share_of_words": n[mask].sum() / total,
                           "predicted": predicted[mask].sum() / total, "actual": actual[mask].sum() / total})
    return result


def multi_task(heldout):
    """Fit references on every domain; compare ability from one source against all other domains."""
    data, result = _DATA, []
    refs = [m for m in data.models if m != heldout]
    for dimensions, method in ((1, "irt1d"), (2, "irt2d")):
        fit = data.fit(refs, data.domains, dimensions)
        for target in data.domains:
            sources = [d for d in data.domains if d != target]
            frames = [data.table[heldout, d] for d in sources]
            base = {"model": heldout, "target": name(target), "method": method,
                    "actual": data.score(heldout, target, "wer")}

            def predict(source):
                return irt_metrics(data, fit, fit.ability(source), target)["wer"]

            for d, frame in zip(sources, frames):
                result.append({**base, "setting": "single_source", "draw": name(d), "predicted": predict(frame)})
            result.append({**base, "setting": "all_sources", "draw": "all",
                           "predicted": predict(pd.concat(frames, ignore_index=True))})
            kept = [data.table[heldout, d] for d in unpaired(sources, target)]
            result.append({**base, "setting": "all_unpaired_sources", "draw": "all",
                           "predicted": predict(pd.concat(kept, ignore_index=True))})
            for rep in range(MULTI_REPS):
                # Same total utterance budget as one source, spread over all of them.
                part = [f.iloc[data.sample(d, rep)[:len(f) // len(sources)]] for d, f in zip(sources, frames)]
                result.append({**base, "setting": "all_sources_same_budget", "draw": str(rep),
                               "predicted": predict(pd.concat(part, ignore_index=True))})
    return result


# --- aggregate-rate methods -------------------------------------------------------------------

def simple_pool(data):
    result = []
    for size in range(2, len(data.models)):
        for refs in combinations(data.models, size):
            for heldout in (m for m in data.models if m not in refs):
                for (source, target), metric in product(permutations(data.domains, 2), METRICS):
                    values = simple_predictions(data.score(heldout, source, metric),
                                                data.scores(refs, source, metric), data.scores(refs, target, metric))
                    actual = data.score(heldout, target, metric)
                    result += [{"model": heldout, "source": name(source), "target": name(target), "n_refs": size,
                                "refs": "|".join(refs), "metric": metric, "method": method, "predicted": value,
                                "actual": actual} for method, value in values.items()]
    return result


def simple_sizes(data):
    result = []
    for heldout, (source, target) in product(data.models, permutations(data.domains, 2)):
        refs = [m for m in data.models if m != heldout]
        ref_target, actual = data.scores(refs, target, "wer"), data.score(heldout, target, "wer")
        for rep in range(SOURCE_REPS):
            order = data.sample(source, rep)
            for size in SOURCE_SIZES:
                if size < len(order):
                    # References are rescored on the same utterances, so item difficulty cancels.
                    index = order[:size]
                    floor = 0.5 / data.counts[heldout, source][index, 2].sum()
                    values = simple_predictions(data.score(heldout, source, "wer", index),
                                                data.scores(refs, source, "wer", index), ref_target, floor)
                    result += [{"model": heldout, "source": name(source), "target": name(target), "method": method,
                                "n_source": size, "rep": rep, "predicted": value, "actual": actual}
                               for method, value in values.items()]
    return result


def simple_breakdown(data):
    """Ratio applies one multiplier to the mean reference contribution of every length and error type."""
    result = []
    for heldout, (source, target) in product(data.models, permutations(data.domains, 2)):
        refs = [m for m in data.models if m != heldout]
        score = data.score(heldout, source, "wer") / data.scores(refs, source, "wer").mean()
        mean = np.mean([data.counts[m, target] for m in refs], axis=0)
        base = {"model": heldout, "source": name(source), "target": name(target)}
        result += breakdown(data, base, "ratio", score * mean[:, 0], score * mean[:, 1], heldout, target)
    return result


def simple_multi(data):
    result = []
    for heldout, target in product(data.models, data.domains):
        refs = [m for m in data.models if m != heldout]
        sources = [d for d in data.domains if d != target]
        own = np.array([data.score(heldout, d, "wer") for d in sources])
        ref = np.array([data.scores(refs, d, "wer") for d in sources])
        ref_target = data.scores(refs, target, "wer")
        base = {"model": heldout, "target": name(target), "actual": data.score(heldout, target, "wer")}
        for d, o, r in zip(sources, own, ref):
            values = simple_predictions(o, r, ref_target)
            result += [{**base, "setting": "single_source", "draw": name(d), "method": m, "predicted": v}
                       for m, v in values.items()]
        # Several sources are combined in the log domain, where all of these methods are linear.
        for setting, chosen in (("all_sources", sources), ("all_unpaired_sources", unpaired(sources, target))):
            index = [sources.index(d) for d in chosen]
            combined = {
                "refmean": ref_target.mean(),
                "ratio": np.exp(np.log(own[index] / ref[index].mean(axis=1)).mean()) * ref_target.mean(),
                "loglog": simple_predictions(np.exp(np.log(own[index]).mean()),
                                             np.exp(np.log(ref[index]).mean(axis=0)), ref_target)["loglog"],
            }
            result += [{**base, "setting": setting, "draw": "all", "method": m, "predicted": v}
                       for m, v in combined.items()]
    return result


# --- summaries --------------------------------------------------------------------------------

def absolute_error(frame):
    return frame.assign(error_pp=100 * (frame.predicted - frame.actual).abs())


def paired_comparison(difference: pd.Series, seed=0, draws=10000):
    """Gain per held-out model: bootstrap over models and an exact two-sided sign-flip p-value."""
    values = difference.to_numpy(float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    flips = (np.array(list(product((1, -1), repeat=len(values)))) * values).mean(axis=1)
    return {"gain_pp": values.mean(), "ci_low": np.percentile(means, 2.5), "ci_high": np.percentile(means, 97.5),
            "models_better": int((values > 0).sum()), "n_models": len(values),
            "p_signflip": np.mean(np.abs(flips) >= abs(values.mean()) - 1e-12)}


def holm(pvalues):
    """Holm step-down adjustment, for the family of baselines compared with one method."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1)
    return result


def summarize_main(predictions):
    full = absolute_error(predictions[predictions.n_refs == predictions.n_refs.max()])
    grouped = full.groupby(["metric", "method"])
    main = grouped.error_pp.agg(mae_pp="mean", median_pp="median", p90_pp=lambda x: x.quantile(0.9), n="count")
    main["mean_abs_log_error"] = full.assign(
        log=np.abs(np.log(full.predicted.clip(lower=1e-4) / full.actual))).groupby(["metric", "method"]).log.mean()
    by_target = full.pivot_table(index=["metric", "method"], columns="target", values="error_pp")
    comparisons = []
    for metric, group in full.groupby("metric"):
        per_model = group.pivot_table(index="model", columns="method", values="error_pp")
        for method in ("irt2d", "irt1d"):
            block = [{"metric": metric, "method": method, "baseline": baseline,
                      **paired_comparison(per_model[baseline] - per_model[method])}
                     for baseline in METHODS if baseline not in (method, "raw") and
                     not (method == "irt1d" and baseline == "irt2d")]
            for record, value in zip(block, holm([r["p_signflip"] for r in block])):
                comparisons.append({**record, "p_holm": value})
    return main.join(by_target).reset_index(), pd.DataFrame(comparisons)


def summarize_pools(predictions):
    """Pool-size curve (every subset) and the effect of removing one reference model."""
    frame = absolute_error(predictions)
    per_subset = frame.groupby(["metric", "method", "n_refs", "model", "refs"]).error_pp.mean().reset_index()
    curve = per_subset.groupby(["metric", "method", "n_refs"]).error_pp.agg(
        mae_pp="mean", median_pp="median", p10_pp=lambda x: x.quantile(0.1), p90_pp=lambda x: x.quantile(0.9),
        worst_pp="max", n_subsets="count").reset_index()
    largest = frame.n_refs.max()
    removal = []
    full = per_subset[per_subset.n_refs == largest].set_index(["metric", "method", "model"]).error_pp
    for row in per_subset[per_subset.n_refs == largest - 1].itertuples():
        everyone = set(per_subset.model.unique())
        removed = (everyone - set(row.refs.split("|")) - {row.model}).pop()
        removal.append({"metric": row.metric, "method": row.method, "removed": removed, "model": row.model,
                        "mae_pp": row.error_pp, "change_pp": row.error_pp - full[row.metric, row.method, row.model]})
    removal = pd.DataFrame(removal)
    # Each variant averages the 7 held-out models other than the removed one.
    removal = removal.groupby(["metric", "method", "removed"])[["mae_pp", "change_pp"]].mean().reset_index()
    return curve, removal


def pairwise_order(predictions):
    """Hold out two models at once and predict both from the same references, then compare order.

    A leave-one-out ranking would give each model a different reference set, which distorts any
    method built on the reference mean. Sharing references removes that artifact.
    """
    largest = predictions.n_refs.max()
    frame = predictions[predictions.n_refs == largest - 1]
    result = []
    for (metric, method, refs, source, target), group in frame.groupby(["metric", "method", "refs", "source", "target"]):
        a, b = group.iloc[0], group.iloc[1]
        predicted, actual = np.sign(a.predicted - b.predicted), np.sign(a.actual - b.actual)
        if actual:
            result.append({"metric": metric, "method": method, "source": source, "target": target,
                           "correct": 0.5 if predicted == 0 else float(predicted == actual)})
    result = pd.DataFrame(result)
    return result.groupby(["metric", "method"]).correct.agg(order_accuracy="mean", n="count").reset_index()


def summarize_sizes(sizes, predictions):
    full = predictions[(predictions.n_refs == predictions.n_refs.max()) & (predictions.metric == "wer")]
    everything = full.assign(n_source=-1, rep=0)[["model", "source", "target", "method", "n_source", "rep",
                                                  "predicted", "actual"]]
    frame = absolute_error(pd.concat([sizes, everything], ignore_index=True))
    draws = frame.groupby(["method", "n_source", "rep"]).error_pp.mean().reset_index()
    result = draws.groupby(["method", "n_source"]).error_pp.agg(
        mae_pp="mean", draw_sd_pp=lambda x: x.std(ddof=0), n_draws="count").reset_index()
    result["n_source"] = result.n_source.replace(-1, 10**9)
    result = result.sort_values(["method", "n_source"])
    result["n_source"] = result.n_source.map(lambda v: "all" if v == 10**9 else str(v))
    return result


def summarize_breakdown(parts):
    parts = parts.assign(signed_pp=100 * (parts.predicted - parts.actual),
                         absolute_pp=100 * (parts.predicted - parts.actual).abs(),
                         predicted_pp=100 * parts.predicted, actual_pp=100 * parts.actual)
    columns = ["share_of_words", "predicted_pp", "actual_pp", "signed_pp", "absolute_pp"]
    return parts.groupby(["method", "target", "length", "kind"])[columns].mean().reset_index()


def summarize_multi(multi):
    frame = absolute_error(multi)
    cells = frame.groupby(["method", "setting", "model", "target"]).error_pp.mean().reset_index()
    summary = cells.groupby(["method", "setting"]).error_pp.agg(mae_pp="mean", n_cells="count").reset_index()
    per_model = cells.groupby(["setting", "method", "model"]).error_pp.mean()
    comparisons = []
    for setting in ("all_sources", "all_unpaired_sources"):
        for method in ("ratio", "loglog", "irt1d", "irt2d"):
            gain = per_model["single_source", method] - per_model[setting, method]
            comparisons.append({"comparison": f"{method}: single_source -> {setting}", **paired_comparison(gain)})
        for baseline in ("ratio", "loglog", "irt1d"):
            gain = per_model[setting, baseline] - per_model[setting, "irt2d"]
            comparisons.append({"comparison": f"{setting}: {baseline} -> irt2d", **paired_comparison(gain)})
    return summary, pd.DataFrame(comparisons)


# --- model assumption checks ------------------------------------------------------------------

def _fit_expectations(fit, rows, mi, ii):
    n = rows.n_ref.to_numpy(float)
    p_error = expit(fit.difficulty[ii] - (fit.theta[mi] * fit.loadings[ii]).sum(axis=1))
    rate = np.exp(np.clip(fit.gamma[ii] - fit.eta[mi], -100, 30))
    return n, p_error, n * rate


def _assumption_statistics(rows, fit, families):
    models = sorted(rows.model.unique())
    mi = rows.model.map({m: i for i, m in enumerate(models)}).to_numpy()
    ii = np.array([fit.items[key] for key in item_keys(rows)])
    n, p_error, mean_ins = _fit_expectations(fit, rows, mi, ii)
    errors = (rows["sub"] + rows["del"]).to_numpy(float)
    insertions = rows["ins"].to_numpy(float)
    variance = np.maximum(n * p_error * (1 - p_error), 1e-9)
    residual = (errors - n * p_error) / np.sqrt(variance)
    matrix = np.full((len(models), len(fit.items)), np.nan)
    matrix[mi, ii] = residual
    corr = np.corrcoef(matrix)
    pairs = list(combinations(range(len(models)), 2))
    same = [corr[a, b] for a, b in pairs if families[models[a]] == families[models[b]]]
    other = [corr[a, b] for a, b in pairs if families[models[a]] != families[models[b]]]
    return {
        # Weighting by expected counts keeps near-zero-mean cells from dominating the Pearson sums.
        "ins_dispersion": ((insertions - mean_ins) ** 2).sum() / mean_ins.sum(),
        "ins_share_above_n_ref": (insertions > n).mean(),
        "ins_max": insertions.max(),
        "err_dispersion": ((errors - n * p_error) ** 2).sum() / variance.sum(),
        "residual_corr_same_family": np.mean(same) if same else np.nan,
        "residual_corr_other_family": np.mean(other) if other else np.nan,
    }


def assumption_task(task):
    """Parametric bootstrap: simulate from the fit, refit, and compare the same statistics."""
    dimensions, families, replicate = task
    data = _DATA
    rows = data.rows.reset_index(drop=True)
    fit = CountIRT(dimensions, data.regularization, data.seed).fit(rows)
    if replicate >= 0:
        models = sorted(rows.model.unique())
        mi = rows.model.map({m: i for i, m in enumerate(models)}).to_numpy()
        ii = np.array([fit.items[key] for key in item_keys(rows)])
        n, p_error, mean_ins = _fit_expectations(fit, rows, mi, ii)
        rng = np.random.default_rng([data.seed, dimensions, replicate])
        rows = rows.assign(**{"sub": rng.binomial(n.astype(int), p_error), "del": 0, "ins": rng.poisson(mean_ins)})
        fit = CountIRT(dimensions, data.regularization, data.seed).fit(rows)
    return {"dimensions": dimensions, "replicate": replicate, **_assumption_statistics(rows, fit, families)}


def summarize_assumptions(records):
    result = []
    for dimensions, group in records.groupby("dimensions"):
        observed, simulated = group[group.replicate < 0].iloc[0], group[group.replicate >= 0]
        for statistic in records.columns.drop(["dimensions", "replicate"]):
            values = simulated[statistic]
            result.append({"dimensions": dimensions, "statistic": statistic, "observed": observed[statistic],
                           "simulated_mean": values.mean(), "simulated_min": values.min(),
                           "simulated_max": values.max(), "n_simulations": len(values)})
    return pd.DataFrame(result)


# --- entry point ------------------------------------------------------------------------------

def run_extras(rows, *, regularization, seed, families, jobs=1, simulations=20):
    data = Data(rows.reset_index(drop=True), regularization, seed)
    pool_tasks = [(refs, pair) for size in range(len(data.models) - 1, 1, -1)
                  for refs in combinations(data.models, size) for pair in combinations(data.domains, 2)]
    check_tasks = [(d, families, r) for d in (1, 2) for r in range(-1, simulations)]
    predictions, sizes, parts, seeds, multi, checks = simple_pool(data), simple_sizes(data), [], [], [], []
    parts += simple_breakdown(data)
    multi += simple_multi(data)
    with ProcessPoolExecutor(max_workers=jobs, initializer=_start, initargs=(data,)) as executor:
        check_futures = [executor.submit(assumption_task, task) for task in check_tasks]
        multi_futures = [executor.submit(multi_task, model) for model in data.models]
        for p, s, b, r in executor.map(pool_task, pool_tasks, chunksize=2):
            predictions += p
            sizes += s
            parts += b
            seeds += r
        for future in multi_futures:
            multi += future.result()
        checks = [future.result() for future in check_futures]
    predictions, sizes, parts = pd.DataFrame(predictions), pd.DataFrame(sizes), pd.DataFrame(parts)
    multi, checks = pd.DataFrame(multi), pd.DataFrame(checks)
    main, comparisons = summarize_main(predictions)
    curve, removal = summarize_pools(predictions)
    multi_summary, multi_comparisons = summarize_multi(multi)
    seed_frame = absolute_error(pd.DataFrame(seeds))
    return {
        "predictions_all_pools": predictions,
        "main": main, "comparisons": comparisons, "pool_size": curve, "single_model_removal": removal,
        "pairwise_order": pairwise_order(predictions), "source_size": summarize_sizes(sizes, predictions),
        "multi_source": multi_summary, "multi_source_comparisons": multi_comparisons, "multi_source_cells": multi,
        "breakdown": summarize_breakdown(parts),
        "seed_sensitivity": seed_frame.groupby("seed").error_pp.mean().rename("mae_pp").reset_index(),
        "assumptions": summarize_assumptions(checks),
    }
