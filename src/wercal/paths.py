import os
from pathlib import Path

DATA_DIR=Path(os.environ.get("WERCAL_DATA_DIR", Path(__file__).parents[2] / "data"))


def manifest_path(corpus, split):
    return DATA_DIR / "manifests" / f"{corpus}_{split}.parquet"


def hyps_path(model, corpus, split, guard=None):
    return DATA_DIR / (f"hyps_{guard}" if guard else "hyps") / model.replace("/", "__") / f"{corpus}_{split}.jsonl"


def responses_path(model, corpus, split, guard=None):
    return DATA_DIR / (f"responses_{guard}" if guard else "responses") / f"{corpus}_{split}" / f"{model.replace('/', '__')}.parquet"
