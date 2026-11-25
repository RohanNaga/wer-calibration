"""Leave-one-model-out cross-domain prediction with held-out target counts sealed."""

from __future__ import annotations

import json
from itertools import permutations

import numpy as np
import pandas as pd

from wercal.irt.counts import CountIRT
from wercal.score import corpus_wer

KEYS = ["dataset", "split", "utt_id"]
COUNTS = ["n_ref", "sub", "del", "ins"]


def validate_responses(rows: pd.DataFrame) -> None:
    required = {"model", *KEYS, *COUNTS}
    if rows.empty or required - set(rows):
        raise ValueError(f"empty response matrix or missing columns: {required - set(rows)}")
    if rows[list(required)].isna().any().any():
        raise ValueError("response matrix contains null values")
    if rows.duplicated(["model", *KEYS]).any():
        raise ValueError("duplicate model/utterance responses")
    counts = rows[COUNTS].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or not (counts == np.floor(counts)).all():
        raise ValueError("error counts must be finite nonnegative integers")
    if (rows.n_ref <= 0).any() or (rows["sub"] + rows["del"] > rows.n_ref).any():
        raise ValueError("invalid reference counts or sub+del exceeds n_ref")
    if rows.groupby(KEYS).n_ref.nunique().max() != 1:
        raise ValueError("models disagree on reference word counts")
    if "ref" in rows and rows.groupby(KEYS).ref.nunique().max() != 1:
        raise ValueError("models disagree on normalized references")
    models = set(rows.model)
    for _, domain in rows.groupby(["dataset", "split"]):
        if set(domain.model) != models:
            raise ValueError("every model must have responses on every domain")
        item_sets = [set(group.utt_id) for _, group in domain.groupby("model")]
        if any(items != item_sets[0] for items in item_sets[1:]):
            raise ValueError("models must be scored on identical utterances")


def evaluate(rows: pd.DataFrame, *, methods=("raw", "ratio", "irt1d"), regularization=1.0,
             seed=0, families: dict[str, str] | None = None, ablate_families=False):
    validate_responses(rows)
    if set(methods) - {"raw", "ratio", "irt1d", "irt2d"}:
        raise ValueError("unknown calibration method")
    models = sorted(rows.model.unique())
    if len(models) < 3:
        raise ValueError("leave-one-model-out evaluation requires at least three models")
    domains = sorted(set(zip(rows.dataset, rows.split)))
    if len(domains) < 2:
        raise ValueError("at least two domains are required")
    if ablate_families and (not families or set(models) - set(families)):
        raise ValueError("family ablations require a family for every model")
    domains_by_key = {(model, ds, split): group.reset_index(drop=True)
                      for (model, ds, split), group in rows.groupby(["model", "dataset", "split"])}
    totals = rows.groupby(["model", "dataset", "split"], sort=True)[COUNTS].sum()
    wer = (totals[["sub", "del", "ins"]].sum(axis=1) / totals.n_ref).rename("wer").reset_index()
    wers = {(r.model, r.dataset, r.split): r.wer for r in wer.itertuples()}
    predictions, skipped = [], []
    variants = {"all": None}
    if ablate_families:
        variants.update({f"drop_{family}": family for family in sorted(set(families.values()))})
    for heldout in models:
        for variant, excluded_family in variants.items():
            refs = [m for m in models if m != heldout and
                    (excluded_family is None or families[m] != excluded_family)]
            if len(refs) < 2:
                skipped.append({"model": heldout, "reference_variant": variant,
                                "reason": "fewer than two reference models"})
                continue
            fitted = {}
            for source_domain, target_domain in permutations(domains, 2):
                source = domains_by_key[(heldout, *source_domain)]
                # Target outcomes are deliberately not passed into any calibration method.
                target_items = domains_by_key[(refs[0], *target_domain)][KEYS + ["n_ref"]]
                ref_source = float(np.mean([wers[(m, *source_domain)] for m in refs]))
                ref_target = float(np.mean([wers[(m, *target_domain)] for m in refs]))
                source_wer = wers[(heldout, *source_domain)]
                for method in methods:
                    ability = []
                    calibrated_score = None
                    if method == "raw":
                        predicted = source_wer
                    elif method == "ratio":
                        if ref_source == 0:
                            raise ValueError(f"ratio undefined: zero reference WER on {source_domain}")
                        calibrated_score = source_wer / ref_source
                        predicted = calibrated_score * ref_target
                    else:
                        dimensions = 1 if method == "irt1d" else 2
                        pair = tuple(sorted([source_domain, target_domain]))
                        cache_key = (method, pair)
                        if cache_key not in fitted:
                            reference = pd.concat([domains_by_key[(m, *domain)]
                                                   for m in refs for domain in pair], ignore_index=True)
                            fitted[cache_key] = CountIRT(dimensions, regularization, seed).fit(reference)
                        predicted, ability = fitted[cache_key].predict(source, target_items)
                    actual = wers[(heldout, *target_domain)]
                    predictions.append({
                        "model": heldout, "source": "/".join(source_domain), "target": "/".join(target_domain),
                        "method": method, "reference_variant": variant, "reference_models": json.dumps(refs),
                        "source_wer": source_wer, "reference_source_wer": ref_source,
                        "reference_target_wer": ref_target, "calibrated_score": calibrated_score,
                        "ability": json.dumps(ability), "predicted_wer": predicted, "actual_wer": actual,
                        "absolute_error_pp": 100 * abs(predicted - actual),
                    })
    return wer, pd.DataFrame(predictions), skipped
