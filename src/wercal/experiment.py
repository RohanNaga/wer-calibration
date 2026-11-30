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


def run_task(config, task_id, device, batch_size, guard=None):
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
                        batch_size=batch_size, seed=config.seed, guard=guard)
    manifest = load_manifest(dataset.corpus, dataset.split)
    responses = score_model(manifest, load_hyps(output), model.id)
    out = paths.responses_path(model.id, dataset.corpus, dataset.split, guard)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp.parquet")
    responses.to_parquet(temporary, index=False)
    temporary.replace(out)
    write_json(out.with_suffix(".meta.json"), {"manifest_sha256": file_hash(paths.manifest_path(
        dataset.corpus, dataset.split)), "hypotheses_sha256": file_hash(output), "sha256": file_hash(out)})
    LOG.info("%s %s: WER %.2f%%", model.id, dataset.domain, 100 * corpus_wer(responses))


def load_responses(config, guard=None):
    """Read every task's verified response file; returns (rows, {relative path: sha256}).

    With a guard, Whisper rows come from the guarded decoding and all others stay frozen.
    """
    import pandas as pd
    frames, hashes = [], {}
    for model, dataset in config.tasks:
        path = paths.responses_path(model.id, dataset.corpus, dataset.split,
                                    guard if model.family == "whisper" else None)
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


def run_evaluation(config, ablate_families, regularization=None, capped=False, guard=None):
    from wercal.eval.cross_dataset import evaluate
    rows, hashes = load_responses(config, guard)
    capped_rows = None
    if capped:
        rows, capped_rows = cap_insertions(rows)
    # Evaluation-only overrides: tune IRT regularization on dev without re-running inference,
    # and the capped-insertion sensitivity check. Each writes its own report directory.
    suffix = ("" if regularization is None else f"_reg{regularization:g}") + ("_capins" if capped else "")
    suffix += f"_{guard}" if guard else ""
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
        "git_commit": commit, "git_dirty": dirty, "whisper_guard": guard,
        "insertions_capped_at_n_ref": capped, "capped_rows_by_model": capped_rows,
    })
    print(summary.to_string(index=False))
    print(f"Results: {result}")


def run_extra_analyses(config, regularization=None, capped=False, jobs=1):
    """Post hoc analyses on saved responses (baselines, uncertainty, pools, MER, curves, checks)."""
    from wercal.eval import cross_dataset, extras
    from wercal.irt import counts
    rows, hashes = load_responses(config)
    if capped:
        rows, _ = cap_insertions(rows)
    regularization = config.regularization if regularization is None else regularization
    frames = extras.run_extras(rows, regularization=regularization, seed=config.seed, jobs=jobs,
                               families={model.id: model.family for model in config.models})
    result = paths.DATA_DIR / (f"extras_reg{regularization:g}" + ("_capins" if capped else ""))
    result.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(result / f"{name}.csv", index=False)
    code = {Path(m.__file__).name: file_hash(Path(m.__file__)) for m in (extras, cross_dataset, counts)}
    write_json(result / "provenance.json", {
        "experiment_sha256": config.identity, "regularization": regularization, "seed": config.seed,
        "responses": hashes, "code_sha256": code, "insertions_capped_at_n_ref": capped, "post_hoc": True,
        "python": platform.python_version(), "created_utc": datetime.now(timezone.utc).isoformat()})
    print(frames["main"].to_string(index=False))
    print(f"Extras: {result}")


def whisper_tasks(config):
    return [i for i, (model, _) in enumerate(config.tasks) if model.family == "whisper"]


def guard_code():
    """Hashes of the files that define guarded decoding and scoring."""
    from wercal import normalize, score
    from wercal.asr import runner
    return {Path(m.__file__).name: file_hash(Path(m.__file__)) for m in (runner, normalize, score)}


def check_guard_selection(config, guard, selection):
    """Test may be decoded only with the guard that dev selected, with the same decoding code."""
    from wercal.asr.runner import GUARDS
    if config.phase != "test":
        return
    if selection is None:
        raise ValueError("test requires --selection pointing to the dev guard selection.json")
    chosen = read_json(selection)
    if chosen["selected"] != guard:
        raise ValueError(f"dev selected {chosen['selected']}, not {guard}")
    if chosen["options"] != GUARDS or chosen["code_sha256"] != guard_code():
        raise ValueError("dev selection was made with different guard settings or code")
    others = [g for g in GUARDS if g != guard and (paths.DATA_DIR / f"hyps_{g}").exists()]
    if others:
        raise ValueError(f"test already has guarded hypotheses for {others}")


def run_guard(config, guard, device, batch_size, selection=None):
    """Decode every Whisper task with one guard; resumable like run-task."""
    check_guard_selection(config, guard, selection)
    for task_id in whisper_tasks(config):
        model, dataset = config.tasks[task_id]
        print(f"== guard {guard} task {task_id}: {model.id} {dataset.domain}", flush=True)
        run_task(config, task_id, device, batch_size, guard)


def guard_table(config, guards):
    """Per-cell WER and loop counts for each decoding of the Whisper models."""
    records, hashes = [], {}
    for guard in guards:
        rows, found = load_responses(config, None if guard == "greedy" else guard)
        hashes[guard] = found
        rows = rows[rows.model.isin({m.id for m in config.models if m.family == "whisper"})]
        for (model, dataset, split), cell in rows.groupby(["model", "dataset", "split"]):
            errors = cell[["sub", "del", "ins"]].sum()
            records.append({"guard": guard, "model": model, "dataset": dataset, "split": split,
                            "wer_pct": 100 * errors.sum() / cell.n_ref.sum(),
                            **{f"{k}_pct": 100 * v / cell.n_ref.sum() for k, v in errors.items()},
                            "n_loops": int((cell["ins"] > 2 * cell.n_ref + 5).sum()),
                            "n_empty": int((cell.hyp == "").sum())})
    import pandas as pd
    return pd.DataFrame(records), hashes


def run_guard_select(config):
    """Dev only: choose the decoding with the lowest mean Whisper WER over models and domains."""
    from wercal.asr.runner import GUARDS
    if config.phase != "dev":
        raise ValueError("the guard is selected on development data")
    guards = ["greedy", *GUARDS]
    table, hashes = guard_table(config, guards)
    mean = table.groupby("guard").wer_pct.mean().reindex(guards)
    result = paths.DATA_DIR / "guards"
    result.mkdir(parents=True, exist_ok=True)
    table.to_csv(result / "table.csv", index=False)
    write_json(result / "selection.json", {
        "selected": mean.idxmin(), "mean_wer_pct": mean.to_dict(), "options": GUARDS, "responses": hashes,
        "code_sha256": guard_code(), "experiment_sha256": config.identity, "post_hoc": True,
        "created_utc": datetime.now(timezone.utc).isoformat()})
    print(table.round(2).to_string(index=False))
    print(mean.round(3).to_string())
    print(f"selected: {mean.idxmin()}")


def run_loops(config, regularization=None, selection=None, jobs=1):
    """Compare insertion models. Dev selects one; test scores only that one and the frozen Poisson."""
    from wercal.eval import extras, loops
    from wercal.irt import counts, insertions
    code = {Path(m.__file__).name: file_hash(Path(m.__file__)) for m in (extras, loops, counts, insertions)}
    result = paths.DATA_DIR / "loops"
    regularization = config.regularization if regularization is None else regularization
    candidates = list(insertions.CANDIDATES)
    if config.phase == "test":
        if selection is None:
            raise ValueError("test requires --selection pointing to the dev selection.json")
        if (result / "predictions.csv").exists():
            raise ValueError(f"test has already been scored: {result}")
        chosen = read_json(selection)
        if chosen["code_sha256"] != code or chosen["regularization"] != regularization:
            raise ValueError("dev selection was made with different code or regularization")
        if chosen["selected"] == "poisson":
            raise ValueError("dev selected the frozen Poisson model; nothing to score on test")
        candidates = ["poisson", chosen["selected"]]
    rows, hashes = load_responses(config)
    predictions = loops.evaluate_candidates(extras.Data(rows, regularization, config.seed), candidates, jobs)
    summary, comparisons = loops.summarize(predictions)
    result.mkdir(parents=True, exist_ok=True)
    record = {"code_sha256": code, "regularization": regularization, "responses": hashes, "post_hoc": True,
              "created_utc": datetime.now(timezone.utc).isoformat()}
    if config.phase == "dev":
        write_json(result / "selection.json", {**loops.select(predictions)[1], **record})
    else:
        write_json(result / "provenance.json", {**record, "selected": candidates[1]})
    for name, frame in (("predictions", predictions), ("summary", summary), ("comparisons", comparisons)):
        frame.to_csv(result / f"{name}.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(comparisons.round(3).to_string(index=False))


def run_discrimination(config, regularization=None, selection=None, jobs=1):
    """Discrimination-only IRT against frozen 1D/2D IRT. Test is scored once, and only if dev improved on 1D."""
    from wercal.eval import cross_dataset, extras
    from wercal.eval import discrimination as ev
    from wercal.irt import counts, discrimination
    regularization = config.regularization if regularization is None else regularization
    modules = (cross_dataset, ev, extras, counts, discrimination)
    code = {f"{Path(m.__file__).parent.name}/{Path(m.__file__).name}": file_hash(Path(m.__file__)) for m in modules}
    result = paths.DATA_DIR / "discrimination"
    if config.phase == "test":
        if selection is None:
            raise ValueError("test requires --selection pointing to the dev selection.json")
        if (result / "predictions.csv").exists():
            raise ValueError(f"test has already been scored: {result}")
        chosen = read_json(selection)
        if chosen["code_sha256"] != code or chosen["regularization"] != regularization:
            raise ValueError("dev selection was made with different code or regularization")
        if not chosen["score_test"]:
            raise ValueError("dev did not improve on 1D IRT, or the validity gate failed; test is not scored")
    rows, hashes = load_responses(config)
    data = extras.Data(rows, regularization, config.seed)
    predictions, items = ev.evaluate(data, diagnostics=config.phase == "dev", jobs=jobs)
    summary, comparisons = ev.summarize(predictions)
    record = {"code_sha256": code, "regularization": regularization, "responses": hashes, "post_hoc": True,
              "discrimination": ev.discrimination_summary(items),
              "created_utc": datetime.now(timezone.utc).isoformat()}
    if config.phase == "dev":
        import pandas as pd
        mae = summary.set_index("method").mae_pp
        saved = pd.read_csv(paths.DATA_DIR / f"evaluation_reg{regularization:g}" / "summary.csv")
        saved = saved[saved.reference_variant == "all"].set_index("method").mae_pp
        gap = {m: float(mae[m] - saved[m]) for m in ("irt1d", "irt2d")}
        gate = all(abs(v) <= 0.02 for v in gap.values())
        record |= {"gate_gap_pp": gap, "gate_passed": gate, "mae_pp": mae.to_dict(),
                   "score_test": bool(gate and mae[ev.NEW] < mae["irt1d"])}
    result.mkdir(parents=True, exist_ok=True)
    write_json(result / ("selection.json" if config.phase == "dev" else "provenance.json"), record)
    for label, frame in (("predictions", predictions), ("summary", summary), ("comparisons", comparisons),
                         ("items", items)):
        frame.to_csv(result / f"{label}.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(comparisons.round(3).to_string(index=False))
    print({k: v for k, v in record.items() if k in ("gate_gap_pp", "gate_passed", "score_test", "discrimination")})


def run_cross_corpus(config, step="score", selection=None, draws=200, jobs=1):
    """Cross-corpus protocol. Steps: score (dev selects ridges; test once), then test-only bootstrap and sensitivity."""
    import pandas as pd
    from wercal.eval import cross_corpus as cc
    from wercal.eval import cross_dataset, extras
    from wercal.irt import counts, offset
    modules = (cross_dataset, cc, extras, counts, offset)
    code = {f"{Path(m.__file__).parent.name}/{Path(m.__file__).name}": file_hash(Path(m.__file__)) for m in modules}
    result = paths.DATA_DIR / "cross_corpus"
    dev = config.phase == "dev"
    if dev and step != "score":
        raise ValueError("bootstrap and sensitivity run on test only")
    if not dev:
        if selection is None:
            raise ValueError("test requires --selection pointing to the dev selection.json")
        chosen = read_json(selection)
        if chosen["code_sha256"] != code or chosen["regularization"] != config.regularization:
            raise ValueError("dev selection was made with different code or regularization")
        if not chosen["gate_passed"]:
            raise ValueError("the dev validity gate failed; test is not scored")
        scored = (result / "predictions.csv").exists()
        if step == "score" and scored:
            raise ValueError(f"test has already been scored: {result}")
        if step != "score" and not scored:
            raise ValueError("score test before the bootstrap and sensitivity steps")
    rows, hashes = load_responses(config)
    regularization = 0.3 if dev else config.regularization
    data = extras.Data(rows, regularization, config.seed)
    record = {"code_sha256": code, "regularization": regularization, "responses": hashes, "post_hoc": True,
              "created_utc": datetime.now(timezone.utc).isoformat()}
    specs = cc.dev_specs() if dev else {
        **{m: (m, None) for m in cc.FROZEN}, **{m: (m, g) for m, g in chosen["ridges"].items()}}
    result.mkdir(parents=True, exist_ok=True)
    if step == "bootstrap":
        parts = result / "draws"
        parts.mkdir(exist_ok=True)
        todo = [d for d in range(draws) if not (parts / f"{d:04d}.csv").exists()]
        LOG.info("%d of %d draws to run", len(todo), draws)

        def save(frame):
            target = parts / f"{int(frame.draw.iloc[0]):04d}.csv"
            frame.to_csv(target.with_suffix(".tmp"), index=False)
            target.with_suffix(".tmp").replace(target)

        cc.run_draws(data, {m: specs[m] for m in cc.BOOTSTRAP_IRT}, todo, jobs, save)
        irt = pd.concat([pd.read_csv(parts / f"{d:04d}.csv") for d in range(draws)])
        simple = cc.simple_draws(data, 2000)
        both = cc.summarize_draws(irt, cc.DRAW_COMPARISONS)
        wide = cc.summarize_draws(simple, cc.DRAW_COMPARISONS[:2])
        out = pd.concat([wide.assign(source="2000 simple draws"), both.assign(source="refit draws")])
        out.to_csv(result / "grouped_intervals.csv", index=False)
        simple.to_csv(result / "simple_draws.csv", index=False)
        print(out.round(3).to_string(index=False))
        return
    if step == "sensitivity":
        guarded, _ = load_responses(config, "fallback")
        small = rows[rows.model.isin(cc.REPORT_POOL) & (rows.dataset != "ami_sdm")]
        small_guarded = guarded[guarded.model.isin(cc.REPORT_POOL) & (guarded.dataset != "ami_sdm")]
        for label, table in (("guarded", guarded), ("report_pool", small), ("report_pool_guarded", small_guarded)):
            predictions = cc.evaluate(extras.Data(table, regularization, config.seed), specs, jobs)
            if label == "guarded":
                gap = cc.gate_gap(predictions, pd.read_csv(paths.DATA_DIR / "evaluation_fallback" / "predictions.csv"))
                print("gap from saved guarded predictions (pp):", gap)
            predictions.to_csv(result / f"{label}_predictions.csv", index=False)
            summary, comparisons = cc.summarize(predictions), cc.compare(predictions)
            summary.to_csv(result / f"{label}_summary.csv", index=False)
            comparisons.to_csv(result / f"{label}_comparisons.csv", index=False)
            print("==", label)
            print(summary.round(3).to_string(index=False))
            print(comparisons.round(3).to_string(index=False))
        return
    predictions = cc.evaluate(data, specs, jobs)
    if dev:
        predictions.to_csv(result / "candidates.csv", index=False)
        ridges = cc.select(predictions)
        mae = extras.absolute_error(predictions).groupby("method").error_pp.mean()
        predictions = cc.selected(predictions, ridges)
        record |= {"ridges": ridges, "candidate_mae_pp": mae.to_dict(),
                   "edge_of_grid": [m for m, g in ridges.items() if g in (cc.GRID[0], cc.GRID[-1])]}
    saved = pd.read_csv(paths.DATA_DIR / ("evaluation_reg0.3" if dev else "evaluation") / "predictions.csv")
    record["gate_gap_pp"] = cc.gate_gap(predictions, saved)
    record["gate_passed"] = record["gate_gap_pp"] <= 0.02
    summary, comparisons = cc.summarize(predictions), cc.compare(predictions)
    for label, frame in (("predictions", predictions), ("summary", summary), ("comparisons", comparisons)):
        frame.to_csv(result / f"{label}.csv", index=False)
    write_json(result / ("selection.json" if dev else "provenance.json"), record)
    print(summary.round(3).to_string(index=False))
    print(comparisons.round(3).to_string(index=False))
    print({k: v for k, v in record.items() if k in ("ridges", "candidate_mae_pp", "edge_of_grid", "gate_gap_pp",
                                                    "gate_passed")})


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
    evaluation.add_argument("--guard", help="use guarded Whisper responses; writes evaluation*_<guard>/")
    evaluation.add_argument("--cap-insertions", action="store_true",
                            help="sensitivity check: cap each utterance's insertions at n_ref; writes evaluation*_capins/")
    sub.add_parser("analyze", help="score consistency and latent-dimension summaries over all models")
    extra = sub.add_parser("extras", help="post hoc CPU analyses on saved responses; writes extras_reg<value>*/")
    extra.add_argument("--regularization", type=float, help="override IRT L2 strength")
    extra.add_argument("--cap-insertions", action="store_true")
    extra.add_argument("--jobs", type=int, default=1)
    guard = sub.add_parser("guard", help="post hoc: decode the Whisper models with one loop guard")
    guard.add_argument("--name", required=True)
    guard.add_argument("--device", default="cpu")
    guard.add_argument("--batch-size", type=int, default=1)
    guard.add_argument("--selection", type=Path, help="dev guards/selection.json; required on test")
    sub.add_parser("guard-select", help="post hoc: choose the Whisper decoding on dev by WER")
    loop = sub.add_parser("loops", help="post hoc insertion models: select on dev, then score once on test")
    loop.add_argument("--regularization", type=float, help="override IRT L2 strength")
    loop.add_argument("--selection", type=Path, help="dev selection.json; required on test")
    loop.add_argument("--jobs", type=int, default=1)
    disc = sub.add_parser("discrimination", help="post hoc discrimination-only IRT: dev, then score once on test")
    disc.add_argument("--regularization", type=float, help="override IRT L2 strength")
    disc.add_argument("--selection", type=Path, help="dev selection.json; required on test")
    disc.add_argument("--jobs", type=int, default=1)
    cross = sub.add_parser("cross-corpus", help="post hoc cross-corpus comparison with the report's choices")
    cross.add_argument("--step", choices=["score", "bootstrap", "sensitivity"], default="score")
    cross.add_argument("--selection", type=Path, help="dev selection.json; required on test")
    cross.add_argument("--draws", type=int, default=200)
    cross.add_argument("--jobs", type=int, default=1)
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
    elif args.stage == "guard":
        run_guard(config, args.name, args.device, args.batch_size, args.selection)
    elif args.stage == "guard-select":
        run_guard_select(config)
    elif args.stage == "cross-corpus":
        run_cross_corpus(config, args.step, args.selection, args.draws, args.jobs)
    else:
        if args.regularization is not None and not (args.regularization > 0 and math.isfinite(args.regularization)):
            parser.error("--regularization must be positive and finite")
        if args.stage == "extras":
            run_extra_analyses(config, args.regularization, args.cap_insertions, args.jobs)
            return
        if args.stage == "loops":
            run_loops(config, args.regularization, args.selection, args.jobs)
            return
        if args.stage == "discrimination":
            run_discrimination(config, args.regularization, args.selection, args.jobs)
            return
        run_evaluation(config, args.ablate_families, args.regularization, args.cap_insertions, args.guard)


if __name__ == "__main__":
    main()
