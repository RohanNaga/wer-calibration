"""Plan, prepare, execute and evaluate an experiment from one JSON config."""

from __future__ import annotations

import argparse
import logging
import math
import platform
import subprocess
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from wercal import paths
from wercal.artifacts import exclusive_lock, file_hash, read_json, write_json
from wercal.config import load_config

LOG = logging.getLogger(__name__)


def initialize(config):
    # Each config identity gets its own output tree; edits cannot silently reuse old results.
    paths.DATA_DIR = paths.DATA_DIR / f"{config.name}-{config.identity[:12]}"
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config_path = paths.DATA_DIR / "experiment.json"
    if config_path.exists() and read_json(config_path) != asdict_json(config):
        raise ValueError("experiment output directory contains a different config")
    write_json(config_path, asdict(config))


def asdict_json(config):
    import json
    return json.loads(json.dumps(asdict(config)))


def prepare(config):
    from wercal.data.audio import prepare_audio
    from wercal.data.manifest import build_manifest

    with exclusive_lock(paths.DATA_DIR / "prepare.lock"):
        for dataset in config.datasets:
            target = paths.manifest_path(dataset.corpus, dataset.split)
            metadata = target.with_suffix(".meta.json")
            expected = asdict(dataset)
            if target.exists():
                if not metadata.exists() or read_json(metadata)["sampling"] != expected:
                    raise ValueError(f"manifest metadata mismatch: {target}")
                if read_json(metadata)["sha256"] != file_hash(target):
                    raise ValueError(f"manifest changed: {target}")
            else:
                manifest = build_manifest(dataset.corpus, dataset.split, dataset.n, dataset.seed)
                if len(manifest) != dataset.n:
                    raise ValueError(f"{dataset.domain}: requested {dataset.n} utterances, found {len(manifest)}")
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(".tmp.parquet")
                manifest.to_parquet(temporary, index=False)
                temporary.replace(target)
                write_json(metadata, {"sampling": expected, "sha256": file_hash(target)})
            prepare_audio(dataset.corpus, dataset.split)
            LOG.info("prepared %s", dataset.domain)


def run_task(config, task_id, device, batch_size):
    from wercal.asr.runner import transcribe
    from wercal.data.manifest import load_manifest
    from wercal.score import corpus_wer, load_hyps, score_model
    if not 0 <= task_id < len(config.tasks):
        raise ValueError(f"task id must be between 0 and {len(config.tasks) - 1}")
    model, dataset = config.tasks[task_id]
    checkpoint = paths.DATA_DIR / "models.json"
    if not checkpoint.exists():
        raise ValueError("run cache-models first to resolve and download the fixed checkpoints")
    cached = read_json(checkpoint)[model.id]
    if cached["requested"] != asdict(model):
        raise ValueError("checkpoint metadata does not match the experiment config")
    model = replace(model, revision=cached["resolved_revision"])
    output = transcribe(model, dataset.corpus, dataset.split, device=device,
                        batch_size=batch_size, seed=config.seed)
    manifest = load_manifest(dataset.corpus, dataset.split)
    responses = score_model(manifest, load_hyps(output), model.id)
    out = paths.responses_path(model.id, dataset.corpus, dataset.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp.parquet")
    responses.to_parquet(temporary, index=False)
    temporary.replace(out)
    write_json(out.with_suffix(".meta.json"), {"manifest_sha256": file_hash(paths.manifest_path(
        dataset.corpus, dataset.split)), "hypotheses_sha256": file_hash(output), "sha256": file_hash(out)})
    LOG.info("%s %s: WER %.2f%%", model.id, dataset.domain, 100 * corpus_wer(responses))


def load_responses(config):
    """Read every task's verified response file; returns (rows, {relative path: sha256})."""
    import pandas as pd
    frames, hashes = [], {}
    for model, dataset in config.tasks:
        path = paths.responses_path(model.id, dataset.corpus, dataset.split)
        if not path.exists():
            raise ValueError(f"missing response file; run all inference tasks first: {path}")
        metadata = read_json(path.with_suffix(".meta.json"))
        if metadata["sha256"] != file_hash(path) or metadata["manifest_sha256"] != file_hash(
                paths.manifest_path(dataset.corpus, dataset.split)):
            raise ValueError(f"response/manifest metadata mismatch: {path}")
        frame = pd.read_parquet(path)
        if set(frame.model) != {model.id} or set(frame.dataset) != {dataset.corpus} or set(frame.split) != {dataset.split}:
            raise ValueError(f"incorrect response identity: {path}")
        hashes[str(path.relative_to(paths.DATA_DIR))] = file_hash(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), hashes


def run_analysis(config):
    from wercal.eval.analysis import analyze
    rows, hashes = load_responses(config)
    result = paths.DATA_DIR / "analysis"
    result.mkdir(parents=True, exist_ok=True)
    for name, frame in analyze(rows, config.regularization, config.seed).items():
        frame.to_csv(result / f"{name}.csv", index=False)
    write_json(result / "provenance.json", {"experiment_sha256": config.identity, "responses": hashes,
                                            "created_utc": datetime.now(timezone.utc).isoformat()})
    print(f"Analysis: {result}")


def cap_insertions(rows):
    """Post hoc sensitivity check: limit each utterance's insertions to its reference length.

    Whisper repetition loops can insert hundreds of words into a short segment. Capping bounds
    any one utterance's contribution at 2 x n_ref errors. Returns (rows, capped rows per model).
    """
    capped = rows["ins"] > rows.n_ref
    counts = {model: int(n) for model, n in capped.groupby(rows.model).sum().items() if n}
    return rows.assign(ins=rows["ins"].where(~capped, rows.n_ref)), counts


def run_evaluation(config, ablate_families, regularization=None, capped=False):
    from wercal.eval.cross_dataset import evaluate
    rows, hashes = load_responses(config)
    capped_rows = None
    if capped:
        rows, capped_rows = cap_insertions(rows)
    # Evaluation-only overrides: tune IRT regularization on dev without re-running inference,
    # and the capped-insertion sensitivity check. Each writes its own report directory.
    suffix = ("" if regularization is None else f"_reg{regularization:g}") + ("_capins" if capped else "")
    if regularization is not None:
        config = replace(config, regularization=regularization)
    wer, predictions, skipped = evaluate(
        rows, methods=config.methods,
        regularization=config.regularization, seed=config.seed,
        families={model.id: model.family for model in config.models}, ablate_families=ablate_families,
    )
    result = paths.DATA_DIR / (("evaluation_ablations" if ablate_families else "evaluation") + suffix)
    result.mkdir(parents=True, exist_ok=True)
    wer.to_csv(result / "wer.csv", index=False)
    predictions.to_csv(result / "predictions.csv", index=False)
    summary = predictions.groupby(["reference_variant", "method"]).absolute_error_pp.agg(["mean", "count"])
    summary = summary.rename(columns={"mean": "mae_pp", "count": "n_predictions"}).reset_index()
    summary.to_csv(result / "summary.csv", index=False)
    write_json(result / "skipped.json", skipped)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    write_json(result / "provenance.json", {
        "experiment_sha256": config.identity, "config": asdict(config), "responses": hashes,
        "created_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "git_commit": commit, "git_dirty": dirty,
        "insertions_capped_at_n_ref": capped, "capped_rows_by_model": capped_rows,
    })
    print(summary.to_string(index=False))
    print(f"Results: {result}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--allow-test", action="store_true", help="explicitly allow final-test data access")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("plan", help="list tasks without downloading data or models")
    sub.add_parser("prepare", help="build shared manifests and stage selected audio")
    sub.add_parser("cache-models", help="download and pin model revisions, without loading models")
    run = sub.add_parser("run-task", help="transcribe and score a single model/domain task")
    run.add_argument("--task-id", type=int, required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--batch-size", type=int, default=1)
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--ablate-families", action="store_true")
    evaluation.add_argument("--regularization", type=float,
                            help="override IRT L2 strength; writes evaluation*_reg<value>/")
    evaluation.add_argument("--cap-insertions", action="store_true",
                            help="sensitivity check: cap each utterance's insertions at n_ref; writes evaluation*_capins/")
    sub.add_parser("analyze", help="score consistency and latent-dimension summaries over all models")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = load_config(args.config)
    if args.stage == "plan":
        print(f"{config.name} phase={config.phase} identity={config.identity}")
        print(f"Output: {paths.DATA_DIR / (config.name + '-' + config.identity[:12])}")
        for task_id, (model, dataset) in enumerate(config.tasks):
            print(f"{task_id}\t{model.backend}\t{model.id}@{model.revision}\t{dataset.domain}\tn={dataset.n}")
        print(f"Methods: {', '.join(config.methods)}")
        return
    if config.phase == "test" and not args.allow_test:
        parser.error("final test access requires --allow-test; freeze settings on development data first")
    initialize(config)
    if args.stage == "cache-models":
        from wercal.asr.cache import cache_models
        cache_models(config)
    elif args.stage == "prepare":
        prepare(config)
    elif args.stage == "run-task":
        run_task(config, args.task_id, args.device, args.batch_size)
    elif args.stage == "analyze":
        run_analysis(config)
    else:
        if args.regularization is not None and not (args.regularization > 0 and math.isfinite(args.regularization)):
            parser.error("--regularization must be positive and finite")
        run_evaluation(config, args.ablate_families, args.regularization, args.cap_insertions)


if __name__ == "__main__":
    main()
