"""Offline tests for discrimination-only IRT and its test seal. Synthetic data only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime
from scipy.special import expit

from wercal import paths
from wercal.artifacts import read_json, write_json
from wercal.eval import discrimination as ev
from wercal.eval import extras
from wercal.irt.counts import CountIRT
from wercal.irt.discrimination import DiscriminationIRT, binomial_objective

ROOT = Path(__file__).resolve().parents[1]


def simulate(n_models=8, n_items=300, spread=0.0, n_ref=40, seed=0):
    rng = np.random.default_rng(seed)
    theta, b = np.linspace(-1.5, 1.5, n_models), rng.normal(-0.5, 0.7, 2 * n_items)
    a = np.exp(rng.normal(0, spread, 2 * n_items))
    rows = []
    for m in range(n_models):
        wrong = rng.binomial(n_ref, 1 - expit(a * theta[m] - b))
        ins = rng.poisson(0.05 * n_ref, 2 * n_items)
        rows += [{"model": f"m{m}", "dataset": "xy"[i // n_items], "split": "dev", "utt_id": f"u{i:04d}",
                  "n_ref": n_ref, "sub": w, "del": 0, "ins": k} for i, (w, k) in enumerate(zip(wrong, ins))]
    return pd.DataFrame(rows), a


@pytest.fixture
def rows():
    rng = np.random.default_rng(0)
    return pd.DataFrame([
        {"model": f"m{m}", "dataset": d, "split": "dev", "utt_id": f"u{u:02d}", "n_ref": 1 + (u * 7) % 13,
         "sub": rng.binomial(1 + (u * 7) % 13, 0.1 * (m + 1)), "del": 0, "ins": rng.poisson(0.2 * (m + 1))}
        for m in range(4) for d in ("x", "y", "z") for u in range(20)])


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(3)
    m, u = 4, 15
    mi, ii = np.repeat(np.arange(m), u), np.tile(np.arange(u), m)
    n = rng.integers(1, 12, m * u).astype(float)
    args = (m, mi, ii, n, rng.binomial(n.astype(int), 0.7).astype(float), 0.3, 0.7)
    x = rng.normal(0, 0.8, m + 2 * u)
    numeric = approx_fprime(x, lambda v: binomial_objective(v, *args)[0], 1e-6)
    assert np.allclose(binomial_objective(x, *args)[1], numeric, rtol=1e-3, atol=1e-3)


def test_huge_loading_ridge_recovers_frozen_1d(rows):
    reference = rows[(rows.model != "m0") & rows.dataset.isin(["x", "y"])]
    source = rows[(rows.model == "m0") & (rows.dataset == "x")]
    target = rows[(rows.model == "m0") & (rows.dataset == "y")][["dataset", "split", "utt_id", "n_ref"]]
    plain, _ = CountIRT(1, 0.3, 0).fit(reference).predict(source, target)
    tied, _ = DiscriminationIRT(1, 0.3, 0, 1e7).fit(reference).predict(source, target)
    assert tied == pytest.approx(plain, rel=1e-3)


def test_known_discrimination_is_recovered():
    frame, a = simulate(spread=0.7)
    fit = DiscriminationIRT(1, 0.3, 0).fit(frame)
    estimated = fit.loadings[[fit.items["xy"[i // 300], "dev", f"u{i:04d}"] for i in range(600)], 0]
    assert np.corrcoef(estimated, a)[0, 1] > 0.7
    flat = DiscriminationIRT(1, 0.3, 0).fit(simulate(spread=0.0)[0]).loadings
    assert np.std(estimated) > 2 * np.std(flat)


def test_prediction_ignores_heldout_target_counts(rows):
    changed = rows.copy()
    changed.loc[(changed.model == "m0") & (changed.dataset == "y"), ["sub", "ins"]] = [0, 50]
    values = []
    for frame in (rows, changed):
        ev._start(extras.Data(frame, 0.3, 0), True)
        values.append([r["predicted"] for r in ev.fold(("m0", (("x", "dev"), ("y", "dev"))))[0]
                       if r["target"] == "y/dev"])
    assert np.isfinite(values[0]).all() and np.allclose(*values, atol=1e-12)


def test_fold_reports_every_method_and_item_lengths(rows):
    ev._start(extras.Data(rows, 0.3, 0), False)
    records, items = ev.fold(("m0", (("x", "dev"), ("y", "dev"))))
    assert {r["method"] for r in records} == {ev.NEW, *ev.BASELINES}
    lengths = rows[rows.model == "m1"].set_index(["dataset", "utt_id"]).n_ref
    assert len(items) == 40 and all(lengths[r.dataset, r.utt_id] == r.n_ref for r in items.itertuples())


def test_test_phase_is_sealed(tmp_path, monkeypatch, rows):
    from wercal import experiment
    from wercal.config import load_config
    dev, test = (load_config(ROOT / f"configs/{n}.json") for n in ("expanded_dev", "final_test"))
    monkeypatch.setattr(experiment, "load_responses", lambda config: (rows, {}))
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "dev")
    mae = ev.summarize(ev.evaluate(extras.Data(rows, 0.3, dev.seed), False)[0])[0].set_index("method").mae_pp
    saved = tmp_path / "dev/evaluation_reg0.3"
    saved.mkdir(parents=True)
    pd.DataFrame({"reference_variant": "all", "method": ["irt1d", "irt2d"],
                  "mae_pp": [mae.irt1d + 1, mae.irt2d]}).to_csv(saved / "summary.csv", index=False)
    experiment.run_discrimination(dev, regularization=0.3)
    selection = tmp_path / "dev/discrimination/selection.json"
    record = read_json(selection)
    assert record["gate_passed"] is False and record["score_test"] is False
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "test")
    with pytest.raises(ValueError, match="requires --selection"):
        experiment.run_discrimination(test, 0.3)
    with pytest.raises(ValueError, match="not scored"):
        experiment.run_discrimination(test, 0.3, selection)
    altered = tmp_path / "altered.json"
    write_json(altered, {**record, "score_test": True, "code_sha256": {}})
    with pytest.raises(ValueError, match="different code"):
        experiment.run_discrimination(test, 0.3, altered)
    write_json(altered, {**record, "score_test": True})
    experiment.run_discrimination(test, 0.3, altered)
    scored = pd.read_csv(tmp_path / "test/discrimination/predictions.csv")
    assert set(scored.method) == {ev.NEW, *ev.BASELINES}
    with pytest.raises(ValueError, match="already been scored"):
        experiment.run_discrimination(test, 0.3, altered)
