"""Offline scoring-to-prediction smoke run. All transcripts and results are synthetic."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from wercal import paths
from wercal.artifacts import file_hash, write_json
from wercal.config import DatasetSpec, Experiment, ModelSpec
from wercal.experiment import initialize, run_evaluation
from wercal.score import score_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    config = Experiment("synthetic_smoke", "dev", tuple(ModelSpec(f"synthetic/{i}", f"family{i}")
                        for i in range(3)),
                        (DatasetSpec("librispeech", "dev-clean", 4), DatasetSpec("tedlium2", "dev", 4)),
                        ("raw", "ratio", "irt1d", "irt2d"))
    initialize(config)
    words = "the quick brown fox jumps over the lazy dog today".split()
    for domain_index, dataset in enumerate(config.datasets):
        manifest = pd.DataFrame([{"dataset": dataset.corpus, "split": dataset.split,
                                  "utt_id": str(i), "ref": " ".join(words), "n_ref": len(words)}
                                 for i in range(dataset.n)])
        target = paths.manifest_path(dataset.corpus, dataset.split)
        target.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_parquet(target, index=False)
        for model_index, model in enumerate(config.models):
            errors = (model_index + 1) * (domain_index + 1)
            hyps = {uid: " ".join(["zebra"] * errors + words[errors:]) for uid in manifest.utt_id}
            hypothesis = paths.hyps_path(model.id, dataset.corpus, dataset.split)
            hypothesis.parent.mkdir(parents=True, exist_ok=True)
            with hypothesis.open("w", encoding="utf-8") as stream:
                for uid, text in hyps.items():
                    stream.write(json.dumps({"utt_id": uid, "hyp": text}) + "\n")
            responses = score_model(manifest, hyps, model.id)
            output = paths.responses_path(model.id, dataset.corpus, dataset.split)
            output.parent.mkdir(parents=True, exist_ok=True)
            responses.to_parquet(output, index=False)
            write_json(output.with_suffix(".meta.json"), {"manifest_sha256": file_hash(target),
                       "hypotheses_sha256": file_hash(hypothesis), "sha256": file_hash(output)})
    print("SYNTHETIC SMOKE RUN: these are not ASR benchmark results.")
    run_evaluation(config, ablate_families=False)


if __name__ == "__main__":
    main()
