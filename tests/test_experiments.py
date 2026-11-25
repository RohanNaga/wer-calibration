"""Offline tests for the statistical protocol and orchestration boundaries."""

import io
import json
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from wercal import paths
from wercal.artifacts import file_hash, read_json, write_json
from wercal.config import ModelSpec, load_config
from wercal.data.audio import audio_dir, audio_path, prepare_audio
from wercal.eval.cross_dataset import evaluate, validate_responses
from wercal.irt.counts import CountIRT
from wercal.score import corpus_wer, load_hyps

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def response_matrix():
    result = []
    # Same error multiplier between domains: ratio must predict the target exactly.
    for model, errors in [("a", 1), ("b", 2), ("c", 3)]:
        for dataset, multiplier in [("easy", 1), ("hard", 2)]:
            for uid, n in [("short", 10), ("long", 100)]:
                result.append({"model": model, "dataset": dataset, "split": "dev", "utt_id": uid,
                               "n_ref": n, "sub": errors * multiplier, "del": 0,
                               "ins": errors * multiplier})
    return pd.DataFrame(result)


def test_ratio_uses_corpus_counts_and_excludes_heldout(response_matrix):
    wer, predictions, _ = evaluate(response_matrix, methods=("raw", "ratio"))
    assert len(predictions) == 12
    assert predictions.query("method == 'ratio'").absolute_error_pp.max() < 1e-10
    assert predictions.query("method == 'raw'").absolute_error_pp.min() > 0
    assert wer.query("model == 'a' and dataset == 'easy'").wer.item() == pytest.approx(4 / 110)
    for row in predictions.itertuples():
        assert row.model not in json.loads(row.reference_models)


@pytest.mark.parametrize("method", ["ratio", "irt1d", "irt2d"])
def test_heldout_target_counts_cannot_change_prediction(response_matrix, method):
    _, before, _ = evaluate(response_matrix, methods=(method,))
    changed = response_matrix.copy()
    changed.loc[(changed.model == "a") & (changed.dataset == "hard"), "ins"] = 999
    _, after, _ = evaluate(changed, methods=(method,))
    query = "model == 'a' and source == 'easy/dev' and target == 'hard/dev'"
    first, second = before.query(query).iloc[0], after.query(query).iloc[0]
    assert first.predicted_wer == pytest.approx(second.predicted_wer, abs=1e-10)
    assert first.actual_wer != second.actual_wer


def test_irt_models_insertions_and_allows_wer_above_one(response_matrix):
    rows = response_matrix.copy()
    rows["ins"] = rows.n_ref * 3
    reference = rows[rows.model != "a"]
    model = CountIRT().fit(reference)
    source = rows[(rows.model == "a") & (rows.dataset == "easy")]
    target = reference[reference.dataset == "hard"].drop_duplicates(["dataset", "split", "utt_id"])
    predicted, _ = model.predict(source, target[["dataset", "split", "utt_id", "n_ref"]])
    assert np.isfinite(predicted) and predicted > 1


@pytest.mark.parametrize("failure", ["missing", "duplicate", "fractional", "negative", "bad_correct", "different_n"])
def test_response_validation_rejects_invalid_or_unbalanced_counts(response_matrix, failure):
    rows = response_matrix.copy()
    if failure == "missing":
        rows = rows.iloc[1:]
    elif failure == "duplicate":
        rows = pd.concat([rows, rows.iloc[:1]])
    elif failure == "fractional":
        rows["sub"] = rows["sub"].astype(float)
        rows.loc[0, "sub"] = 0.5
    elif failure == "negative":
        rows.loc[0, "ins"] = -1
    elif failure == "bad_correct":
        rows.loc[0, "sub"] = 1000
    else:
        rows.loc[0, "n_ref"] = 12
    with pytest.raises(ValueError):
        validate_responses(rows)


def test_zero_reference_wer_is_an_explicit_error(response_matrix):
    response_matrix.loc[response_matrix.model != "a", ["sub", "del", "ins"]] = 0
    with pytest.raises(ValueError, match="zero reference WER"):
        evaluate(response_matrix, methods=("ratio",))


def test_family_ablations_record_insufficient_reference_groups(response_matrix):
    _, predictions, skipped = evaluate(response_matrix, methods=("ratio",),
                                      families={"a": "x", "b": "y", "c": "z"}, ablate_families=True)
    assert len(skipped) == 6
    assert len(predictions) == 12  # all + dropping the heldout model's own family


def test_configs_and_plan_do_not_download_or_create_data(tmp_path, monkeypatch, capsys):
    from wercal.experiment import main
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "absent")
    for file in (ROOT / "configs").glob("*.json"):
        config = load_config(file)
        assert config.tasks
        main(["--config", str(file), "plan"])
    assert "pilot_dev" in capsys.readouterr().out
    assert not paths.DATA_DIR.exists()


def test_test_data_requires_explicit_flag(tmp_path, monkeypatch):
    from wercal.experiment import main
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "absent")
    with pytest.raises(SystemExit):
        main(["--config", str(ROOT / "configs/final_test.json"), "prepare"])
    assert not paths.DATA_DIR.exists()


def test_config_rejects_mixed_dev_and_test(tmp_path):
    config = json.loads((ROOT / "configs/pilot_dev.json").read_text())
    config["datasets"][0]["split"] = "test-clean"
    target = tmp_path / "bad.json"
    write_json(target, config)
    with pytest.raises(ValueError, match="separate"):
        load_config(target)


def test_audio_preparation_selects_ids_resamples_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    manifest = pd.DataFrame([{"utt_id": "wanted", "ref": "hello", "n_ref": 1,
                              "dataset": "librispeech", "split": "dev-clean"}])
    target = paths.manifest_path("librispeech", "dev-clean")
    target.parent.mkdir(parents=True)
    manifest.to_parquet(target, index=False)
    encoded = io.BytesIO()
    sf.write(encoded, np.ones((800, 2)) * 0.1, 8000, format="WAV")
    examples = [{"id": uid, "text": "HELLO", "audio": {"bytes": encoded.getvalue()}}
                for uid in ("unwanted", "wanted")]
    monkeypatch.setattr("wercal.data.audio.stream_split", lambda *a, **k: iter(examples))
    prepare_audio("librispeech", "dev-clean")
    samples, rate = sf.read(audio_path("librispeech", "dev-clean", "wanted"))
    assert rate == 16000 and len(samples) == 1600 and samples.ndim == 1
    assert len(list(audio_dir("librispeech", "dev-clean").glob("*.wav"))) == 1
    monkeypatch.setattr("wercal.data.audio.stream_split", lambda *a, **k: pytest.fail("must reuse staged audio"))
    prepare_audio("librispeech", "dev-clean")


def test_inference_resume_and_failure_release_lock(tmp_path, monkeypatch):
    from wercal.asr.runner import transcribe
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    manifest = pd.DataFrame([{"utt_id": str(i), "ref": "hello", "n_ref": 1} for i in range(3)])
    target = paths.manifest_path("librispeech", "dev-clean")
    target.parent.mkdir(parents=True)
    manifest.to_parquet(target, index=False)
    monkeypatch.setattr("wercal.asr.runner.require_audio", lambda *a: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=lambda *a: None,
                                                            cuda=SimpleNamespace(is_available=lambda: False)))
    calls = []

    class FakeRunner:
        resolved_revision = "abc"

        def transcribe(self, audio):
            calls.extend(audio)
            if len(calls) == 2:
                raise RuntimeError("simulated interruption")
            return ["hello"] * len(audio)

    monkeypatch.setattr("wercal.asr.runner.create_runner", lambda *a: FakeRunner())
    spec = ModelSpec("fake/model", "fake")
    with pytest.raises(RuntimeError, match="interruption"):
        transcribe(spec, "librispeech", "dev-clean")
    output = paths.hyps_path(spec.id, "librispeech", "dev-clean")
    assert len(load_hyps(output)) == 1
    assert not output.with_suffix(".lock").exists()
    transcribe(spec, "librispeech", "dev-clean")
    assert len(load_hyps(output)) == 3 and len(calls) == 4
    monkeypatch.setattr("wercal.asr.runner.create_runner", lambda *a: pytest.fail("already complete"))
    transcribe(spec, "librispeech", "dev-clean")
    with pytest.raises(ValueError, match="incompatible"):
        transcribe(replace(spec, revision="different"), "librispeech", "dev-clean")
    assert not output.with_suffix(".lock").exists()


def test_duplicate_hypotheses_and_zero_denominator_are_rejected(tmp_path):
    file = tmp_path / "hyps.jsonl"
    file.write_text('{"utt_id":"a","hyp":"hello"}\n' * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_hyps(file)
    with pytest.raises(ValueError, match="positive"):
        corpus_wer(pd.DataFrame([{"n_ref": 0, "sub": 0, "del": 0, "ins": 0}]))


def test_checkpoint_downloads_keep_resolved_revision_on_retry(tmp_path, monkeypatch):
    from wercal.asr.cache import cache_models
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    config = load_config(ROOT / "configs/pilot_dev.json")
    resolutions, downloads = [], []

    class FakeApi:
        def model_info(self, model, revision):
            resolutions.append(model)
            return SimpleNamespace(sha="fixed-commit")

    monkeypatch.setattr("wercal.asr.cache.HfApi", FakeApi)
    monkeypatch.setattr("wercal.asr.cache.snapshot_download", lambda *a, **kw: downloads.append(kw["revision"]))
    monkeypatch.setattr("wercal.asr.cache.hf_hub_download", lambda *a, **kw: downloads.append(kw["revision"]))
    cache_models(config)
    cache_models(config)
    assert len(resolutions) == 3  # second call must not re-resolve main
    assert downloads == ["fixed-commit"] * 6


def test_complete_local_orchestration_with_fake_asr(tmp_path, monkeypatch):
    from wercal.experiment import initialize, prepare, run_evaluation, run_task
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    config = replace(load_config(ROOT / "configs/pilot_dev.json"),
                     methods=("raw", "ratio", "irt1d", "irt2d"))
    config = replace(config, datasets=tuple(replace(d, n=3) for d in config.datasets))
    initialize(config)

    def fixture_manifest(corpus, split, n, seed):
        return pd.DataFrame([{"dataset": corpus, "split": split, "utt_id": str(i),
                              "ref": "hello world", "n_ref": 2} for i in range(n)])

    monkeypatch.setattr("wercal.data.manifest.build_manifest", fixture_manifest)
    monkeypatch.setattr("wercal.data.audio.prepare_audio", lambda *a: None)
    monkeypatch.setattr("wercal.asr.runner.require_audio", lambda *a: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=lambda *a: None,
                                                            cuda=SimpleNamespace(is_available=lambda: False)))

    class FakeRunner:
        resolved_revision = "pinned"

        def transcribe(self, audio):
            return ["hello zebra"] * len(audio)

    monkeypatch.setattr("wercal.asr.runner.create_runner", lambda *a: FakeRunner())
    from dataclasses import asdict
    write_json(paths.DATA_DIR / "models.json", {m.id: {"requested": asdict(m), "resolved_revision": "pinned"}
                                               for m in config.models})
    prepare(config)
    prepare(config)  # idempotent and hash-checked
    for task_id in range(len(config.tasks)):
        run_task(config, task_id, "cpu", 1)
    run_evaluation(config, ablate_families=False)
    predictions = pd.read_csv(paths.DATA_DIR / "evaluation/predictions.csv")
    assert len(predictions) == 24
    assert np.isfinite(predictions.predicted_wer).all()
    provenance = read_json(paths.DATA_DIR / "evaluation/provenance.json")
    assert len(provenance["responses"]) == 6
    # Modified response files cannot silently enter a report.
    model, dataset = config.tasks[0]
    response_path = paths.responses_path(model.id, dataset.corpus, dataset.split)
    modified = pd.read_parquet(response_path)
    modified.loc[0, "ins"] = 500
    modified.to_parquet(response_path, index=False)
    with pytest.raises(ValueError, match="metadata mismatch"):
        run_evaluation(config, ablate_families=False)


def test_experiment_does_not_silently_shrink_sample(tmp_path, monkeypatch):
    from wercal.experiment import initialize, prepare
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    config = load_config(ROOT / "configs/pilot_dev.json")
    initialize(config)
    monkeypatch.setattr("wercal.data.manifest.build_manifest", lambda *a: pd.DataFrame([{"utt_id": "a"}]))
    with pytest.raises(ValueError, match="requested 100"):
        prepare(config)
    assert not (paths.DATA_DIR / "prepare.lock").exists()


@pytest.mark.parametrize("model_type,multilingual", [("whisper", False), ("whisper", True), ("wav2vec2", False)])
def test_transformers_adapter_obeys_model_specific_generation_contract(tmp_path, monkeypatch, model_type, multilingual):
    from wercal.asr.runner import TransformersRunner
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float16="fp16", float32="fp32",
                       cuda=SimpleNamespace(is_available=lambda: False), inference_mode=nullcontext))
    model = SimpleNamespace(config=SimpleNamespace(model_type=model_type, _commit_hash="abc"),
                            generation_config=SimpleNamespace(is_multilingual=multilingual), eval=lambda: None)

    class FakePipeline:
        def __init__(self):
            self.model = model

        def __call__(self, audio, **kwargs):
            assert audio[0]["sampling_rate"] == 16000
            assert len(audio[0]["raw"]) > 30 * 16000
            if model_type == "whisper":
                assert kwargs["return_timestamps"] is True
                generation = kwargs["generate_kwargs"]
                if not multilingual and ({"task", "language"} & set(generation)):
                    raise ValueError("English-only Whisper rejects task/language arguments")
                if multilingual:
                    assert generation["language"] == "english" and generation["task"] == "transcribe"
            else:
                assert "generate_kwargs" not in kwargs
                assert kwargs["chunk_length_s"] > 2 * kwargs["stride_length_s"]
            return [{"text": "hello"}]

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=lambda *a, **k: FakePipeline()))
    wav = tmp_path / "long.wav"
    sf.write(wav, np.zeros(31 * 16000), 16000)
    runner = TransformersRunner(ModelSpec("fake/model", "fake"), "cpu")
    assert runner.transcribe([wav]) == ["hello"]
