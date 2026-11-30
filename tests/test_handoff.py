"""Checks behind HANDOFF.md: what 1D and 2D IRT use, the AMI sampling key, and the exported result tables."""

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from wercal.data.manifest import pairing_key
from wercal.irt.counts import CountIRT

RESULTS = Path(__file__).resolve().parents[1] / "results"
needs_results = pytest.mark.skipif(not RESULTS.exists(), reason="results/ is not part of this copy")


def make_rows(models=5, items=40):
    rng = np.random.default_rng(0)
    rows = []
    for domain, offset in (("x", 2.0), ("y", 0.5)):
        b, l = rng.normal(0, 0.8, items), rng.normal(0, 1, items)
        n = rng.integers(5, 20, items)
        for m in range(models):
            p = expit(offset + 0.3 * m + (m - 2) * 0.6 * l - b)
            rows.append(pd.DataFrame({"model": f"m{m}", "dataset": domain, "split": "dev",
                                      "utt_id": [f"u{i:02d}" for i in range(items)], "n_ref": n,
                                      "sub": rng.binomial(n, 1 - p), "del": 0, "ins": rng.poisson(0.1 * n)}))
    return pd.concat(rows, ignore_index=True)


def test_1d_uses_only_error_totals_but_2d_uses_which_utterances():
    rows = make_rows()
    refs = rows[rows.model != "m0"]
    source = rows[(rows.model == "m0") & (rows.dataset == "x")].reset_index(drop=True)
    target = rows[(rows.model == "m0") & (rows.dataset == "y")][["dataset", "split", "utt_id", "n_ref"]]
    slots = np.repeat(np.arange(len(source)), source.n_ref)
    moved = source.copy()
    moved["sub"] = np.bincount(np.random.default_rng(1).choice(slots, source["sub"].sum(), replace=False),
                               minlength=len(source))
    moved["ins"] = np.random.default_rng(2).permutation(source["ins"].to_numpy())
    assert moved["sub"].sum() == source["sub"].sum() and not moved["sub"].equals(source["sub"])
    one, two = CountIRT(1, 0.3, 0).fit(refs), CountIRT(2, 0.3, 0).fit(refs)
    assert one.predict(moved, target)[0] == pytest.approx(one.predict(source, target)[0], abs=1e-5)
    assert abs(two.predict(moved, target)[0] - two.predict(source, target)[0]) > 1e-3


def test_ami_key_drops_the_meeting_and_pairs_microphones():
    """Documents a known quirk: changing this key changes every sampled AMI segment."""
    ihm, sdm = "AMI_EN2002a_H00_MEE073_0023050_0023188", "AMI_EN2002a_sdm_MEE073_0023050_0023188"
    assert pairing_key("ami_ihm", ihm) == pairing_key("ami_sdm", sdm) == "\x01_MEE073_0023050_0023188"
    other = "AMI_ES2004a_H01_MEE073_0023050_0023188"
    assert pairing_key("ami_ihm", other) == pairing_key("ami_ihm", ihm)  # meeting id is lost
    assert pairing_key("librispeech", "1-2-3") == "1-2-3"


@needs_results
@pytest.mark.parametrize("split", ["dev", "test"])
def test_exported_counts_are_complete_and_hold_no_text(split):
    for name in ("counts", "counts_guarded"):
        rows = pd.read_parquet(RESULTS / split / f"{name}.parquet")
        assert list(rows) == ["model", "dataset", "split", "utt_id", "n_ref", "sub", "del", "ins"]
        assert len(rows) == 8 * 5 * 500 and not rows.duplicated(["model", "dataset", "split", "utt_id"]).any()
    ihm, sdm = (rows[(rows.dataset == d) & (rows.model == rows.model.iloc[0])].utt_id for d in ("ami_ihm", "ami_sdm"))
    segment = [set(re.sub(r"_(H\d\d|sdm)_", "_", u) for u in ids) for ids in (ihm, sdm)]
    assert segment[0] == segment[1] and len(segment[0]) == 500


@needs_results
@pytest.mark.parametrize("split, folder", [("dev", "evaluation_reg0.3"), ("test", "evaluation")])
def test_exported_wer_matches_counts(split, folder):
    rows = pd.read_parquet(RESULTS / split / "counts.parquet")
    total = rows.groupby(["model", "dataset", "split"])[["n_ref", "sub", "del", "ins"]].sum()
    wer = (total["sub"] + total["del"] + total["ins"]) / total.n_ref
    saved = pd.read_csv(RESULTS / split / folder / "wer.csv").set_index(["model", "dataset", "split"]).wer
    assert len(saved) == 40 and np.allclose(wer.loc[saved.index], saved, atol=1e-12)


@needs_results
def test_results_hold_no_text_columns_or_local_paths():
    files = [p for p in RESULTS.rglob("*") if p.suffix in {".csv", ".json", ".gz"}]
    assert len(files) > 100
    for path in files:
        text = (gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()).decode("utf-8")
        assert not re.search(r"[A-Z]:\\\\|/home/|/Users/|arn:aws|\bi-0[0-9a-f]{15}", text), path
        if path.suffix != ".json":
            assert not {"ref", "hyp", "ref_raw", "text"} & set(text.split("\n", 1)[0].split(",")), path
        else:
            json.loads(text)
