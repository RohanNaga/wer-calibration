"""Shared loading for the independent checks: tables only, no model or evaluation code from src/wercal."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"


def table(name):
    path = RESULTS / name
    return pd.read_csv(path if path.exists() else path.with_name(path.name + ".gz"))


def counts(split, guarded=False):
    rows = pd.read_parquet(RESULTS / split / ("counts_guarded.parquet" if guarded else "counts.parquet"))
    return rows.assign(err=rows["sub"] + rows["del"])


def corpus(domain):
    return "ami" if domain.startswith("ami") else domain.split("/")[0]


def family(model):
    return next(f for f in ("whisper", "parakeet", "hubert", "wav2vec2") if f in model)


def sign_flip(x):
    x = np.asarray(x, float)
    return np.mean([abs(np.dot(s, x)) >= abs(x.sum()) - 1e-9 for s in itertools.product([1, -1], repeat=len(x))])
