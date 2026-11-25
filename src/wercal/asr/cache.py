"""Resolve model revisions and prefetch checkpoints without loading models or GPUs."""

from dataclasses import asdict

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from wercal import paths
from wercal.artifacts import read_json, write_json


def cache_models(config):
    target = paths.DATA_DIR / "models.json"
    cached = read_json(target) if target.exists() else {}
    result = {}
    for model in config.models:
        previous = cached.get(model.id)
        # Preserve a previously resolved main revision across retries of this experiment.
        if previous and previous["requested"] != asdict(model):
            raise ValueError("cached checkpoint configuration changed")
        revision = previous["resolved_revision"] if previous else HfApi().model_info(
            model.id, revision=model.revision).sha
        if model.backend == "nemo":
            hf_hub_download(model.id, filename=model.id.rsplit("/", 1)[-1] + ".nemo", revision=revision)
        else:
            snapshot_download(model.id, revision=revision,
                              allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt", "*.model", "*.tiktoken"])
        result[model.id] = {"requested": asdict(model), "resolved_revision": revision}
        # Save each successful download so a retry cannot change already resolved revisions.
        write_json(target, {**cached, **result})
    write_json(target, result)
