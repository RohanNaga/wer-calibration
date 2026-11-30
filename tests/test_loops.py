"""Offline tests for the candidate insertion models and the dev-selection seal."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime
from scipy.special import gammaln
from scipy.stats import nbinom

from wercal import paths
from wercal.eval import extras, loops
from wercal.irt.counts import CountIRT
from wercal.irt.insertions import CANDIDATES, LogLinear, loglinear, predict_insertions

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def counts():
    rng = np.random.default_rng(1)
    n = rng.integers(1, 12, 40).astype(float)
    domain = np.repeat([0, 1], 20)
    y = rng.poisson(0.1 * n * (1 + 2 * domain), (5, 40)).astype(float)
    y[2, 25] = 300
    return y, n, domain


@pytest.fixture
def rows():
    rng = np.random.default_rng(0)
    return pd.DataFrame([
        {"model": f"m{m}", "dataset": d, "split": "dev", "utt_id": f"u{u:02d}", "n_ref": 1 + (u * 7) % 13,
         "sub": rng.binomial(1 + (u * 7) % 13, 0.1 * (m + 1)), "del": 0,
         "ins": rng.poisson(0.2 * (m + 1)) + (60 if rng.random() < 0.04 else 0)}
        for m in range(4) for d in ("x", "y", "z") for u in range(20)])


@pytest.mark.parametrize("name", ["poisson", "poisson_dom", "nb", "nb_dom"])
def test_gradients_match_finite_differences(counts, name):
    y, n, domain = counts
    model = loglinear(name, 0.3).fit(y, n, domain)
    size = 45 + 2 * name.endswith("_dom") + name.startswith("nb")
    x = np.random.default_rng(2).normal(-1, 0.3, size)
    numeric = approx_fprime(x, lambda v: model.objective(v)[0], 1e-6)
    assert np.allclose(model.objective(x)[1], numeric, rtol=1e-3, atol=1e-2)


def test_negative_binomial_loss_matches_scipy():
    y, size, mean = np.array([0.0, 3.0, 40.0]), 0.4, np.array([0.2, 2.0, 5.0])
    loss, _, _ = LogLinear(negative_binomial=True)._loss(y, np.zeros(3), np.log(mean), np.log(size))
    constant = gammaln(y + 1).sum()  # log(y!) does not depend on the parameters and is dropped
    assert loss + constant == pytest.approx(-nbinom.logpmf(y, size, size / (size + mean)).sum())


def test_poisson_candidate_is_the_frozen_insertion_model(rows):
    data = extras.Data(rows, 0.3, 0)
    loops._start(data, ["poisson"])
    pair = tuple(data.domains[:2])
    for record in loops.fold(("m0", pair)):
        k = int(record["method"][3])
        fit = CountIRT(k, 0.3, 0).fit(rows[(rows.model != "m0") & rows.dataset.isin([d[0] for d in pair])])
        source = data.table["m0", tuple(record["source"].split("/"))]
        expected, _ = fit.predict(source, data.items(tuple(record["target"].split("/"))))
        assert record["predicted"] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("candidate", CANDIDATES)
def test_candidates_are_finite_and_ignore_heldout_target_counts(rows, candidate):
    changed = rows.copy()
    changed.loc[(changed.model == "m0") & (changed.dataset == "y"), "ins"] += 70
    values = []
    for frame in (rows, changed):
        data = extras.Data(frame, 0.3, 0)
        loops._start(data, [candidate])
        records = [r for r in loops.fold(("m0", tuple(data.domains[:2]))) if r["target"] == "y/dev"]
        values.append([r["predicted"] for r in records])
    assert np.isfinite(values[0]).all() and np.allclose(*values, atol=1e-12)


def test_capped_candidates_add_the_reference_excess(counts):
    y, n, domain = counts
    source, target = np.flatnonzero(domain == 0), np.flatnonzero(domain == 1)
    args = (y[1:], n, domain, y[0, source], source, target, 0.3)
    plain = LogLinear(regularization=0.3).fit(np.minimum(y[1:], n), n, domain)
    bulk = plain.rate(n[target], target, plain.heldout_eta(np.minimum(y[0, source], n[source]), n[source], source))
    excess = (np.maximum(y[1:][:, target] - n[target], 0).sum(axis=1) / n[target].sum()).mean()
    assert predict_insertions("cap_refmean", *args) == pytest.approx(bulk + excess)


def test_selection_breaks_ties_toward_the_earlier_candidate():
    frame = pd.DataFrame([{"model": m, "source": "a", "target": "b", "method": "irt2d", "candidate": c,
                           "predicted": p, "actual": 0.1} for m in "xyz"
                          for c, p in (("ratio_ins", 0.2), ("nb", 0.2), ("poisson", 0.3))])
    chosen, record = loops.select(frame)
    assert chosen == "nb" and set(record["nested_choice"].values()) == {"nb"}


def test_test_phase_is_sealed(tmp_path, monkeypatch, rows):
    from wercal import experiment
    from wercal.artifacts import read_json, write_json
    from wercal.config import load_config
    dev, test = (load_config(ROOT / f"configs/{n}.json") for n in ("expanded_dev", "final_test"))
    monkeypatch.setattr(experiment, "load_responses", lambda config: (rows, {}))
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "dev")
    experiment.run_loops(dev, regularization=0.3)
    selection = tmp_path / "dev/loops/selection.json"
    record = read_json(selection)
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "test")
    with pytest.raises(ValueError, match="requires --selection"):
        experiment.run_loops(test)
    altered = tmp_path / "altered.json"
    write_json(altered, {**record, "code_sha256": {}})
    with pytest.raises(ValueError, match="different code"):
        experiment.run_loops(test, selection=altered)
    write_json(altered, {**record, "selected": "poisson"})
    with pytest.raises(ValueError, match="nothing to score"):
        experiment.run_loops(test, selection=altered)
    write_json(altered, {**record, "selected": "nb"})
    experiment.run_loops(replace(test), selection=altered)
    scored = pd.read_csv(tmp_path / "test/loops/predictions.csv")
    assert set(scored.candidate) == {"poisson", "nb"}
    with pytest.raises(ValueError, match="already been scored"):
        experiment.run_loops(test, selection=altered)
