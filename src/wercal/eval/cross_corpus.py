"""Cross-corpus comparison under the protocol in docs/experiment_plan.md."""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations

import numpy as np
import pandas as pd

from wercal.eval.extras import Data, absolute_error, holm, name, paired_comparison
from wercal.irt.counts import CountIRT
from wercal.irt.offset import FORMS, OffsetIRT

FROZEN = {"irt1d": 1, "irt2d": 2}
SIMPLE = ("raw", "refmean", "ratio")
GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 8.0)
FAMILIES = {  # method, baseline: a positive gain means the method is better
    "A": [("ratio", "refmean"), ("irt2d", "refmean"), ("irt2d", "ratio")],
    "B": [("irt1d_c", "irt1d"), ("irt2d_c", "irt2d"), ("irt2d_r", "irt2d")],
    "raw": [("ratio", "raw")],
}
REPORT_POOL = ("openai/whisper-base.en", "openai/whisper-small.en", "facebook/wav2vec2-base-960h",
               "facebook/wav2vec2-large-960h-lv60-self", "nvidia/parakeet-ctc-0.6b")
BOOTSTRAP_IRT = ("irt1d", "irt2d", "irt2d_r")

_STATE = None


def corpus(domain):
    return "ami" if domain[0].startswith("ami") else domain[0]


def pairs(domains):
    return [p for p in combinations(domains, 2) if corpus(p[0]) != corpus(p[1])]


def group_of(domain, utt_id):
    """Resampling unit: LibriSpeech speaker, TED talk, AMI meeting series."""
    pattern = {"librispeech": r"^(\d+)-", "tedlium2": r"^(.+?)-[\d.]+-[\d.]+-<", "ami": r"^AMI_([A-Z]+\d+)[a-z]?_"}
    match = re.match(pattern[corpus(domain)], utt_id)
    if not match:
        raise ValueError(f"cannot find the group of {domain} {utt_id}")
    return match.group(1)


def segment_key(domain, utt_id):
    """AMI ids without the microphone, so IHM and SDM rows can be matched."""
    return re.sub(r"^(AMI_[^_]+)_[^_]+_", r"\1_", utt_id) if corpus(domain) == "ami" else utt_id


# --- predictions ------------------------------------------------------------------------------

def fit_method(data, refs, pair, method, strength):
    if method in FORMS:
        reference = pd.concat([data.rows[(data.rows.model == m) & (data.rows.dataset == d[0])
                                         & (data.rows.split == d[1])] for m in refs for d in pair], ignore_index=True)
        return OffsetIRT(1, data.regularization, data.seed, method, strength).fit(reference)
    if strength is not None:  # dev diagnostic: frozen form at another ridge
        return Data(data.rows, strength, data.seed).fit(refs, pair, FROZEN[method])
    return data.fit(refs, pair, FROZEN[method])


def fold(data, specs, heldout, pair):
    """specs: {label: (method, ridge or None)}; every simple method is always included."""
    refs = [m for m in data.models if m != heldout]
    fits = {label: fit_method(data, refs, pair, *spec) for label, spec in specs.items()}
    result = []
    for source, target in permutations(pair, 2):
        own, mean_target = data.score(heldout, source, "wer"), data.scores(refs, target, "wer").mean()
        predicted = {"raw": own, "refmean": mean_target,
                     "ratio": own / data.scores(refs, source, "wer").mean() * mean_target}
        predicted.update({label: fit.predict(data.table[heldout, source], data.items(target))[0]
                          for label, fit in fits.items()})
        actual = data.score(heldout, target, "wer")
        result += [{"model": heldout, "source": name(source), "target": name(target), "method": label,
                    "predicted": value, "actual": actual} for label, value in predicted.items()]
    return result


def _start(*state):
    global _STATE
    _STATE = state


def _fold_task(task):
    data, specs = _STATE
    return fold(data, specs, *task)


def evaluate(data, specs, jobs=1):
    tasks = [(m, p) for m in data.models for p in pairs(data.domains)]
    with ProcessPoolExecutor(max_workers=jobs, initializer=_start, initargs=(data, specs)) as executor:
        return pd.DataFrame(sum(executor.map(_fold_task, tasks), []))


def dev_specs():
    specs = {m: (m, None) for m in FROZEN}
    specs.update({f"{m}@{g:g}": (m, g) for m in (*FORMS, *FROZEN) for g in GRID})
    return specs


def select(predictions):
    """Lowest dev MAE per new model; ties go to the larger ridge."""
    mae = absolute_error(predictions).groupby("method").error_pp.mean()
    ridges = {}
    for method in FORMS:
        scores = {g: mae[f"{method}@{g:g}"] for g in GRID}
        ridges[method] = min(scores, key=lambda g: (scores[g], -g))
    return ridges


def selected(predictions, ridges):
    """Rename each new model's chosen ridge to the plain method name and drop all other candidates."""
    rename = {f"{m}@{g:g}": m for m, g in ridges.items()}
    frame = predictions.assign(method=predictions.method.replace(rename))
    return frame[~frame.method.str.contains("@")].reset_index(drop=True)


def gate_gap(predictions, saved):
    """Largest absolute difference (pp) from the saved frozen predictions, over every shared prediction."""
    saved = saved[saved.reference_variant == "all"]
    merged = predictions[predictions.method.isin(["ratio", *FROZEN])].merge(
        saved, on=["model", "source", "target", "method"], how="left", validate="one_to_one")
    if merged.predicted_wer.isna().any():
        raise ValueError("saved frozen predictions are missing some cross-corpus predictions")
    return float(100 * (merged.predicted - merged.predicted_wer).abs().max())


# --- summaries --------------------------------------------------------------------------------

def target_group(target):
    return {"ami_ihm": "AMI IHM", "ami_sdm": "AMI SDM"}.get(target.split("/")[0], "other")


def summarize(predictions):
    frame = absolute_error(predictions)
    parts = [frame.assign(subset="all 16 pairs"),
             frame[~(frame.source + frame.target).str.contains("ami_sdm")].assign(subset="report's 10 pairs"),
             frame.assign(subset="target " + frame.target.map(target_group))]
    parts = pd.concat(parts)
    return parts.groupby(["subset", "method"]).error_pp.agg(mae_pp="mean", median_pp="median", n="count").reset_index()


def compare(predictions):
    per_model = absolute_error(predictions).pivot_table(index="model", columns="method", values="error_pp")
    rows = []
    for family, members in FAMILIES.items():
        block = [{"family": family, "method": a, "baseline": b, **paired_comparison(per_model[b] - per_model[a])}
                 for a, b in members]
        for row, value in zip(block, holm([r["p_signflip"] for r in block])):
            row["p_holm"] = value
        rows += block
    return pd.DataFrame(rows)


# --- grouped resampling -----------------------------------------------------------------------

def draw_indices(data, draw):
    """Row indices per domain (into data.table order) for one grouped resample. IHM and SDM share the draw."""
    result = {}
    for domain in data.domains:
        ids = data.table[data.models[0], domain].utt_id
        groups = np.array([group_of(domain, u) for u in ids])
        names = sorted(set(groups))
        # Stream: corpus for AMI (both microphones), otherwise the domain itself.
        label = "ami" if corpus(domain) == "ami" else name(domain)
        rng = np.random.default_rng([data.seed, draw, *label.encode()])
        order = np.argsort([segment_key(domain, u) for u in ids], kind="stable")
        chosen = rng.choice(len(names), len(names))
        result[domain] = np.concatenate([order[groups[order] == names[j]] for j in chosen])
    return result


def resample(data, draw):
    frames = []
    for domain, index in draw_indices(data, draw).items():
        for model in data.models:
            frame = data.table[model, domain].iloc[index].reset_index(drop=True)
            frames.append(frame.assign(utt_id=[f"{i:05d}" for i in range(len(frame))]))
    return Data(pd.concat(frames, ignore_index=True), data.regularization, data.seed)


def per_model_errors(records, draw):
    frame = absolute_error(pd.DataFrame(records))
    return frame.groupby(["model", "method"]).error_pp.mean().reset_index().assign(draw=draw)


def simple_draws(data, draws):
    """Grouped resampling of the methods that need no fit."""
    result = []
    wanted = pairs(data.domains)
    for draw in range(draws):
        index = draw_indices(data, draw)
        wer = {}
        for domain in data.domains:
            for model in data.models:
                wer[model, domain] = data.score(model, domain, "wer", index[domain])
        for heldout in data.models:
            refs = [m for m in data.models if m != heldout]
            errors = {m: [] for m in SIMPLE}
            for source, target in (st for p in wanted for st in permutations(p, 2)):
                mean_source, mean_target = (np.mean([wer[m, d] for m in refs]) for d in (source, target))
                own, actual = wer[heldout, source], wer[heldout, target]
                for method, value in (("raw", own), ("refmean", mean_target),
                                      ("ratio", own / mean_source * mean_target)):
                    errors[method].append(100 * abs(value - actual))
            result += [{"model": heldout, "method": m, "error_pp": np.mean(v), "draw": draw} for m, v in errors.items()]
    return pd.DataFrame(result)


def irt_draw(draw):
    """One grouped resample with full refits."""
    data, specs = _STATE
    sample = resample(data, draw)
    records = sum((fold(sample, specs, m, p) for m in data.models for p in pairs(data.domains)), [])
    return per_model_errors(records, draw)


def summarize_draws(errors, comparisons, seed=0):
    """95% percentile intervals of MAE differences: (a) recognizers fixed, (b) recognizers also resampled."""
    wide = errors.pivot_table(index=["draw", "model"], columns="method", values="error_pp")
    rows = []
    for method, baseline in comparisons:
        table = (wide[baseline] - wide[method]).dropna().unstack("model").to_numpy()
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, table.shape[1], table.shape)
        both = np.take_along_axis(table, picks, axis=1).mean(axis=1)
        fixed = table.mean(axis=1)
        rows.append({"method": method, "baseline": baseline, "draws": len(table), "mean_gain_pp": fixed.mean(),
                     "fixed_low": np.percentile(fixed, 2.5), "fixed_high": np.percentile(fixed, 97.5),
                     "both_low": np.percentile(both, 2.5), "both_high": np.percentile(both, 97.5),
                     "share_positive": (fixed > 0).mean()})
    return pd.DataFrame(rows)


DRAW_COMPARISONS = [("ratio", "raw"), ("ratio", "refmean"), ("irt2d", "refmean"), ("irt2d", "ratio"),
                    ("irt2d_r", "irt2d")]


def run_draws(data, specs, draws, jobs, on_done):
    """Refit draws in parallel; `on_done(frame)` is called after each so a killed run can resume."""
    with ProcessPoolExecutor(max_workers=jobs, initializer=_start, initargs=(data, specs)) as executor:
        for frame in executor.map(irt_draw, draws):
            on_done(frame)
