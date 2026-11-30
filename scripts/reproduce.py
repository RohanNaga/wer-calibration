"""Recompute the main results from results/*/counts*.parquet (no audio, no GPU) and compare with the saved tables.

    python scripts/reproduce.py --split dev  --jobs 8
    python scripts/reproduce.py --split test --jobs 8

Run both from the repository root. Nothing is written. The frozen methods must match within 0.02 pp. The 2D offset
models (irt2d_c, irt2d_r) have several optima, so another machine may land on a different one; they are only reported.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from wercal.eval import cross_corpus as cc
from wercal.eval import cross_dataset, extras

KEY = ["model", "source", "target", "method"]
TOLERANCE_PP = 0.02
UNSTABLE = {"irt2d_c", "irt2d_r"}


def table(path):
    """Read a result CSV, gzipped or not."""
    path = Path(path)
    return pd.read_csv(path if path.exists() else path.with_name(path.name + ".gz"))


def compare(label, new, saved, column):
    merged = new.merge(saved, on=KEY, how="outer", suffixes=("", "_saved"), validate="one_to_one")
    gap = 100 * (merged[column] - merged[f"{column}_saved"]).abs()
    if gap.isna().any():
        raise SystemExit(f"{label}: {int(gap.isna().sum())} predictions are missing on one side")
    print(f"\n{label}: largest difference from the saved predictions (pp)")
    worst = gap.groupby(merged.method).max()
    print(worst.round(4).to_string())
    return worst[[m for m in worst.index if m not in UNSTABLE]].max() <= TOLERANCE_PP


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    root = args.results / args.split
    rows = pd.read_parquet(root / "counts.parquet")

    _, frozen, _ = cross_dataset.evaluate(rows, methods=("raw", "ratio", "irt1d", "irt2d"), regularization=0.3, seed=0)
    saved = table(root / ("evaluation" if args.split == "test" else "evaluation_reg0.3") / "predictions.csv")
    good = compare("Frozen run, 20 pairs", frozen, saved, "predicted_wer")
    print(frozen.groupby("method").absolute_error_pp.mean().rename("MAE (pp)").round(3).to_string())

    ridges = json.loads((args.results / "dev/cross_corpus/selection.json").read_text(encoding="utf-8"))["ridges"]
    specs = {**{m: (m, None) for m in cc.FROZEN}, **{m: (m, g) for m, g in ridges.items()}}
    cross = cc.evaluate(extras.Data(rows, 0.3, 0), specs, args.jobs)
    good &= compare("Cross-corpus run, 16 pairs", cross, table(root / "cross_corpus/predictions.csv"), "predicted")
    summary = cc.summarize(cross)
    print(summary[summary.subset == "all 16 pairs"].drop(columns="subset").round(3).to_string(index=False))
    print("\nReproduced" if good else "\nNOT reproduced: a stable method differs by more than 0.02 pp")
    raise SystemExit(0 if good else 1)


if __name__ == "__main__":
    main()
