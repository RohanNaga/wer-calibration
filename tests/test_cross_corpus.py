"""Offline tests for the cross-corpus protocol. Synthetic data only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime
from scipy.special import expit

from wercal import paths
from wercal.artifacts import read_json, write_json
from wercal.eval import cross_corpus as cc
from wercal.eval import extras
from wercal.irt.offset import FORMS, OffsetIRT, objective

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = [("librispeech", "s-clean"), ("librispeech", "s-other"), ("tedlium2", "s"), ("ami_ihm", "s"), ("ami_sdm", "s")]


def utterance(domain, u):
    if domain[0] == "librispeech":
        return f"{100 + u % 4}-1-{u:04d}"
    if domain[0] == "tedlium2":
        return f"Al-B_{u % 3}-{u}.50-{u + 1}.25-<o,f0,male>"
    return f"AMI_{'ES' if u % 2 else 'EN'}200{u % 2}{'abc'[u % 3]}_{'sdm' if domain[0] == 'ami_sdm' else 'H00'}_S{u % 5}_{u:04d}_x"


def make_rows(models=4, items=16, offsets=(3, 2, 2, 1, 0), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for d, (domain, offset) in enumerate(zip(DOMAINS, offsets)):
        b = rng.normal(0, 0.5, items)
        n = np.random.default_rng(10 + min(d, 3)).integers(4, 14, items)  # IHM and SDM share lengths
        for m in range(models):
            name = cc.REPORT_POOL[m] if m < len(cc.REPORT_POOL) else f"m{m}"
            wrong = rng.binomial(n, 1 - expit(offset - 0.4 * m - b))
            out.append(pd.DataFrame({"model": name, "dataset": domain[0], "split": domain[1],
                                     "utt_id": [utterance(domain, u) for u in range(items)], "n_ref": n,
                                     "sub": wrong, "del": 0, "ins": rng.poisson(0.1 * n)}))
    return pd.concat(out, ignore_index=True)


@pytest.mark.parametrize("form", FORMS)
def test_gradient_matches_finite_differences(form):
    k, free = FORMS[form]
    rng = np.random.default_rng(1)
    m, u, d = 3, 8, 2
    mi, ii = np.repeat(np.arange(m), u), np.tile(np.arange(u), m)
    n = rng.integers(1, 9, m * u).astype(float)
    args = (m, u, d, k, free, mi, ii, np.arange(u) % d, n, rng.binomial(n.astype(int), 0.6).astype(float), 0.4)
    x = rng.normal(0, 0.7, m * k + d + u + u * free)
    assert np.allclose(objective(x, *args)[1], approx_fprime(x, lambda v: objective(v, *args)[0], 1e-6), atol=2e-3)


@pytest.mark.parametrize("form", FORMS)
def test_offset_is_unpenalized_and_predictions_are_consistent(form):
    rows = make_rows(items=60, offsets=(6, 6, 6, 6, 6))
    rows = rows[rows.dataset.isin(["tedlium2", "ami_ihm"])]
    held = rows.model.unique()[0]
    fit = OffsetIRT(1, 0.3, 0, form, 1e6).fit(rows[rows.model != held])
    # With a huge ridge only the offset is free, so it must equal the log odds of each domain.
    for j, dataset in enumerate(["ami_ihm", "tedlium2"]):
        block = rows[(rows.model != held) & (rows.dataset == dataset)]
        right = (block.n_ref - block["sub"]).sum()
        assert fit.offset[j] == pytest.approx(np.log(right / block["sub"].sum()), abs=0.01)
    source = rows[(rows.model == held) & (rows.dataset == "tedlium2")]
    target = rows[(rows.model == held) & (rows.dataset == "ami_ihm")][["dataset", "split", "utt_id", "n_ref"]]
    value, ability = fit.predict(source, target)
    assert len(ability) == FORMS[form][0] + 1 and 0 < value < 1


def test_insertions_equal_the_frozen_model():
    rows = make_rows()
    rows = rows[rows.dataset.isin(["tedlium2", "ami_ihm"])]
    refs, source = rows[rows.model != rows.model.iloc[0]], rows[(rows.model == rows.model.iloc[0])
                                                                & (rows.dataset == "tedlium2")]
    data = extras.Data(rows, 0.3, 0)
    frozen = data.fit(sorted(set(refs.model)), [("ami_ihm", "s"), ("tedlium2", "s")], 2)
    for form in FORMS:
        fit = OffsetIRT(1, 0.3, 0, form, 8.0).fit(refs)
        assert fit.gamma == pytest.approx(frozen.gamma, abs=1e-3)
        assert fit.ability(source)[-1] == pytest.approx(frozen.ability(source)[-1], abs=1e-3)


def test_pairs_are_cross_corpus_only():
    found = {frozenset(p) for p in cc.pairs(sorted(DOMAINS))}
    assert len(found) == 8 and all(cc.corpus(a) != cc.corpus(b) for a, b in map(tuple, found))


def test_predictions_ignore_heldout_target_counts():
    rows = make_rows()
    held, pair = rows.model.iloc[0], (("ami_ihm", "s"), ("tedlium2", "s"))
    changed = rows.copy()
    changed.loc[(changed.model == held) & (changed.dataset == "tedlium2"), ["sub", "ins"]] = [1, 40]
    specs = {m: (m, 0.3) for m in FORMS} | {"irt2d": ("irt2d", None)}
    values = [[r["predicted"] for r in cc.fold(extras.Data(f, 0.3, 0), specs, held, pair) if r["target"] == "tedlium2/s"]
              for f in (rows, changed)]
    assert len(values[0]) == 7 and np.allclose(*values, atol=1e-12)


def test_groups_and_paired_resampling():
    assert cc.group_of(("librispeech", "x"), "1089-134686-0004") == "1089"
    assert cc.group_of(("tedlium2", "x"), "AimeeMullins-1011.28-1022.04-<o,f0,female>") == "AimeeMullins"
    assert cc.group_of(("tedlium2", "x"), "Al-B_1-87-95.87-<o,f0,male>") == "Al-B_1"
    assert cc.group_of(("ami_sdm", "x"), "AMI_EN2002a_sdm_FEO070_0050651_0051022") == "EN2002"
    with pytest.raises(ValueError):
        cc.group_of(("tedlium2", "x"), "nothing")
    data = extras.Data(make_rows(), 0.3, 0)
    index = cc.draw_indices(data, 3)
    ids = {d: [cc.segment_key(d, data.table[data.models[0], d].utt_id[i]) for i in index[d]] for d in data.domains}
    assert ids["ami_ihm", "s"] == ids["ami_sdm", "s"]
    speakers = [cc.group_of(("librispeech", "s-clean"), u) for u in ids["librispeech", "s-clean"]]
    assert all(speakers.count(g) % 4 == 0 for g in set(speakers)) and len(speakers) == 16  # whole groups of 4
    assert any(not np.array_equal(index[d], cc.draw_indices(data, 4)[d]) for d in data.domains)


def test_simple_draws_agree_with_refit_draws():
    data = extras.Data(make_rows(), 0.3, 0)
    simple = cc.simple_draws(data, 2)
    sample = cc.resample(data, 1)
    records = sum((cc.fold(sample, {}, m, p) for m in data.models for p in cc.pairs(data.domains)), [])
    full = cc.per_model_errors(records, 1).set_index(["model", "method"]).error_pp
    quick = simple[simple.draw == 1].set_index(["model", "method"]).error_pp
    assert np.allclose(full.sort_index(), quick.sort_index(), atol=1e-9)


def test_select_prefers_larger_ridge_on_ties():
    rows = [{"method": f"{m}@{g:g}", "predicted": 0.0, "actual": 0.1 if g in (0.3, 3.0) else 0.2}
            for m in FORMS for g in cc.GRID]
    assert cc.select(pd.DataFrame(rows)) == {m: 3.0 for m in FORMS}


def test_intervals_resample_whole_recognizers():
    rows = [{"draw": d, "model": m, "method": k, "error_pp": 1.0 + (k == "b") * m}
            for d in range(50) for m in range(4) for k in "ab"]
    out = cc.summarize_draws(pd.DataFrame(rows), [("a", "b")]).iloc[0]
    assert out.fixed_low == out.fixed_high == 1.5 and out.both_low < 1.5 < out.both_high


def test_test_phase_is_sealed(tmp_path, monkeypatch):
    from wercal import experiment
    from wercal.config import load_config
    dev, test = (load_config(ROOT / f"configs/{n}.json") for n in ("expanded_dev", "final_test"))
    rows = make_rows(models=3, items=8)
    monkeypatch.setattr(experiment, "load_responses", lambda config, guard=None: (rows, {}))
    monkeypatch.setattr(cc, "GRID", (0.3, 1.0))
    truth = cc.evaluate(extras.Data(rows, 0.3, dev.seed), {m: (m, None) for m in cc.FROZEN})
    saved = truth.rename(columns={"predicted": "predicted_wer"}).assign(reference_variant="all")
    for folder, shift in (("dev/evaluation_reg0.3", 0.0), ("test/evaluation", 0.0), ("bad/evaluation_reg0.3", 0.01)):
        (tmp_path / folder).mkdir(parents=True)
        saved.assign(predicted_wer=saved.predicted_wer + shift).to_csv(tmp_path / folder / "predictions.csv", index=False)
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "bad")
    experiment.run_cross_corpus(dev)
    assert read_json(tmp_path / "bad/cross_corpus/selection.json")["gate_passed"] is False
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "dev")
    experiment.run_cross_corpus(dev)
    with pytest.raises(ValueError, match="test only"):
        experiment.run_cross_corpus(dev, "bootstrap")
    selection = tmp_path / "dev/cross_corpus/selection.json"
    record = read_json(selection)
    assert record["gate_passed"] and set(record["ridges"]) == set(FORMS)
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "test")
    for args, message in (((None,), "requires --selection"),
                          ((tmp_path / "bad/cross_corpus/selection.json",), "gate failed")):
        with pytest.raises(ValueError, match=message):
            experiment.run_cross_corpus(test, "score", *args)
    with pytest.raises(ValueError, match="score test before"):
        experiment.run_cross_corpus(test, "bootstrap", selection)
    altered = tmp_path / "altered.json"
    write_json(altered, {**record, "code_sha256": {}})
    with pytest.raises(ValueError, match="different code"):
        experiment.run_cross_corpus(test, "score", altered)
    experiment.run_cross_corpus(test, "score", selection)
    scored = pd.read_csv(tmp_path / "test/cross_corpus/predictions.csv")
    assert set(scored.method) == {*cc.SIMPLE, *cc.FROZEN, *FORMS}
    with pytest.raises(ValueError, match="already been scored"):
        experiment.run_cross_corpus(test, "score", selection)
    experiment.run_cross_corpus(test, "bootstrap", selection, draws=2)
    intervals = pd.read_csv(tmp_path / "test/cross_corpus/grouped_intervals.csv")
    assert len(intervals) == 2 + len(cc.DRAW_COMPARISONS)
