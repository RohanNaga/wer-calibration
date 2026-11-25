"""Validated JSON experiment configs; planning requires no model downloads."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from wercal.artifacts import fingerprint
from wercal.data.corpora import CORPORA


@dataclass(frozen=True)
class ModelSpec:
    id: str
    family: str
    backend: str = "transformers"
    revision: str = "main"


@dataclass(frozen=True)
class DatasetSpec:
    corpus: str
    split: str
    n: int = 100
    seed: int = 0

    @property
    def domain(self) -> str:
        return f"{self.corpus}/{self.split}"


@dataclass(frozen=True)
class Experiment:
    name: str
    phase: str
    models: tuple[ModelSpec, ...]
    datasets: tuple[DatasetSpec, ...]
    methods: tuple[str, ...] = ("raw", "ratio", "irt1d")
    regularization: float = 1.0
    seed: int = 0

    @property
    def identity(self) -> str:
        return fingerprint(asdict(self))

    @property
    def tasks(self):
        return [(model, dataset) for model in self.models for dataset in self.datasets]


def load_config(path: str | Path) -> Experiment:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    config = Experiment(
        **{key: value for key, value in raw.items() if key not in {"models", "datasets", "methods"}},
        models=tuple(ModelSpec(**value) for value in raw["models"]),
        datasets=tuple(DatasetSpec(**value) for value in raw["datasets"]),
        methods=tuple(raw.get("methods", ["raw", "ratio", "irt1d"])),
    )
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config.name):
        raise ValueError("experiment name must contain only letters, numbers, underscore and hyphen")
    if config.phase not in {"dev", "test"} or not math.isfinite(config.regularization) or config.regularization <= 0:
        raise ValueError("phase must be dev or test, and regularization must be positive")
    if len(config.models) < 3 or len({m.id for m in config.models}) != len(config.models):
        raise ValueError("at least three distinct models are required")
    if len(config.datasets) < 2 or len({d.domain for d in config.datasets}) != len(config.datasets):
        raise ValueError("at least two distinct dataset/split domains are required")
    if (not config.methods or len(set(config.methods)) != len(config.methods)
            or set(config.methods) - {"raw", "ratio", "irt1d", "irt2d"}):
        raise ValueError("methods must be drawn from raw, ratio, irt1d, irt2d")
    for model in config.models:
        if model.backend not in {"transformers", "nemo"} or not model.family or not model.revision:
            raise ValueError(f"invalid model specification: {model}")
    for dataset in config.datasets:
        if dataset.corpus not in CORPORA or dataset.split not in CORPORA[dataset.corpus][3] or dataset.n <= 0 or dataset.seed < 0:
            raise ValueError(f"invalid dataset specification: {dataset}")
        if dataset.split.startswith("test") != (config.phase == "test"):
            raise ValueError("development and test splits must use separate experiment configs")
    return config
