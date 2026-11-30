"""Offline tests for the post hoc analyses."""

import itertools

import numpy as np
import pandas as pd
import pytest

from wercal.eval import extras
from wercal.eval.cross_dataset import evaluate


@pytest.fixture
def rows():
    rng = np.random.default_rng(0)
    result = []
    for m, skill in enumerate((0.1, 0.2, 0.25, 0.35)):
        for d, (dataset, hard) in enumerate((("x", 0.5), ("y", 1.0), ("z", 1.8))):
            for u in range(25):
                n = 1 + (u * 7 + d) % 15
                errors = rng.binomial(n, min(0.9, skill * hard))
                result.append({"model": f"m{m}", "dataset": dataset, "split": "dev", "utt_id": f"u{u:02d}",
                               "n_ref": n, "sub": errors, "del": 0, "ins": rng.poisson(0.05 * n * hard)})
    return pd.DataFrame(result)


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(extras, "SOURCE_SIZES", (10,))
    monkeypatch.setattr(extras, "SOURCE_REPS", 2)
    monkeypatch.setattr(extras, "MULTI_REPS", 2)
    monkeypatch.setattr(extras, "SEEDS", (1,))


def pool(data):
    extras._start(data)
    tasks = [(refs, pair) for size in (2, 3) for refs in itertools.combinations(data.models, size)
             for pair in itertools.combinations(data.domains, 2)]
    outputs = [extras.pool_task(task) for task in tasks]
    return pd.DataFrame(sum((o[0] for o in outputs), []) + extras.simple_pool(data))


def test_full_pool_reproduces_the_frozen_evaluation(rows, small):
    mine = pool(extras.Data(rows, 0.3, 0))
    mine = mine[(mine.n_refs == 3) & (mine.metric == "wer")].set_index(["model", "source", "target", "method"])
    _, frozen, _ = evaluate(rows, methods=("raw", "ratio", "irt1d", "irt2d"), regularization=0.3)
    frozen = frozen.set_index(["model", "source", "target", "method"])
    joined = frozen.join(mine[["predicted", "actual"]], how="inner")
    assert len(joined) == len(frozen) == 4 * 6 * 4
    assert np.allclose(joined.predicted, joined.predicted_wer, atol=1e-9)
    assert np.allclose(joined.actual, joined.actual_wer, atol=1e-12)


def test_subset_predictions_match_dropping_the_model_from_the_data(rows, small):
    mine = pool(extras.Data(rows, 0.3, 0))
    _, direct, _ = evaluate(rows[rows.model != "m3"], methods=("ratio", "irt2d"), regularization=0.3)
    chosen = mine[(mine.metric == "wer") & (mine.refs == "m1|m2") & (mine.model == "m0")]
    for row in direct[direct.model == "m0"].itertuples():
        value = chosen[(chosen.source == row.source) & (chosen.target == row.target) & (chosen.method == row.method)]
        assert value.predicted.item() == pytest.approx(row.predicted_wer, abs=1e-9)


def test_no_analysis_reads_heldout_target_counts(rows, small):
    changed = rows.copy()
    changed.loc[(changed.model == "m0") & (changed.dataset == "z"), "ins"] += 50
    collected = []
    for frame in (rows, changed):
        data = extras.Data(frame, 0.3, 0)
        extras._start(data)
        outputs = [*extras.pool_task((("m1", "m2", "m3"), tuple(data.domains[1:]))), extras.multi_task("m0"),
                   extras.simple_pool(data), extras.simple_sizes(data), extras.simple_breakdown(data),
                   extras.simple_multi(data)]
        collected.append([[r["predicted"] for r in records if r["model"] == "m0" and r["target"] == "z/dev"]
                          for records in outputs])
    for first, second in zip(*collected):
        assert first and np.allclose(first, second, atol=1e-12)


def test_mer_is_bounded_and_wer_is_not():
    assert extras.metric_value(1, 400, 2, "wer") > 1
    assert extras.metric_value(1, 400, 2, "mer") < 1
    assert extras.metric_value(1, 0, 4, "wer") == extras.metric_value(1, 0, 4, "mer") == 0.25


def test_loglog_recovers_an_exact_power_law_and_survives_degenerate_references():
    source = np.array([0.02, 0.04, 0.1])
    assert extras.simple_predictions(0.05, source, 2 * source ** 0.7)["loglog"] == pytest.approx(2 * 0.05 ** 0.7)
    equal = extras.simple_predictions(0.05, [0.1, 0.1], [0.2, 0.8])
    assert equal["loglog"] == pytest.approx(0.4)  # geometric mean
    assert np.isfinite(extras.simple_predictions(0.0, [0.0, 0.1], [0.2, 0.3], floor=0.01)["loglog"])


def test_sign_flip_and_holm_match_hand_computation():
    result = extras.paired_comparison(pd.Series([1.0, 2.0, 3.0]))
    assert result["p_signflip"] == pytest.approx(2 / 8)
    assert result["gain_pp"] == 2 and result["models_better"] == 3
    assert extras.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_pairwise_order_shares_references_so_ratio_orders_models_like_raw(rows, small):
    order = extras.pairwise_order(pool(extras.Data(rows, 0.3, 0)))
    order = order[order.metric == "wer"].set_index("method").order_accuracy
    assert order["ratio"] == order["raw"]
    assert order["refmean"] == 0.5  # every comparison is a tie


def test_breakdown_contributions_add_up_to_corpus_wer(rows):
    data = extras.Data(rows, 0.3, 0)
    parts = pd.DataFrame(extras.simple_breakdown(data))
    for (model, source, target), group in parts.groupby(["model", "source", "target"]):
        assert group.actual.sum() == pytest.approx(data.score(model, tuple(target.split("/")), "wer"))


def test_assumption_statistics_detect_overdispersed_insertions(rows):
    families = {m: m for m in rows.model}
    looped = rows.copy()
    looped.loc[::40, "ins"] = 80
    extras._start(extras.Data(rows, 0.3, 0))
    baseline = extras.assumption_task((1, families, -1))["ins_dispersion"]
    extras._start(extras.Data(looped, 0.3, 0))
    assert extras.assumption_task((1, families, -1))["ins_dispersion"] > 3 * baseline


def test_run_extras_end_to_end(rows, small):
    result = extras.run_extras(rows, regularization=0.3, seed=0, families={m: m for m in rows.model.unique()},
                               jobs=1, simulations=2)
    assert set(result["main"].method) == set(extras.METHODS)
    assert set(result["pool_size"].n_refs) == {2, 3}
    assert not any(frame.empty for frame in result.values())


def test_unpaired_sources_drop_only_the_other_ami_microphone():
    domains = [("ami_ihm", "dev"), ("librispeech", "dev-clean"), ("tedlium2", "dev")]
    assert extras.unpaired(domains, ("ami_sdm", "dev")) == domains[1:]
    assert extras.unpaired(domains, ("librispeech", "dev-other")) == domains
