"""Offline tests for guarded Whisper decoding: separate outputs, dev selection and the test seal."""

from types import SimpleNamespace

import pandas as pd
import pytest

from wercal import experiment, paths
from wercal.artifacts import read_json, write_json
from wercal.asr import runner
from wercal.config import DatasetSpec, Experiment, ModelSpec
from wercal.score import score_model

WORDS = "the quick brown fox jumps".split()


def make_config(phase):
    split = "dev-clean" if phase == "dev" else "test-clean"
    return Experiment("guard_test", phase,
                      (ModelSpec("w/a", "whisper"), ModelSpec("w/b", "whisper"), ModelSpec("o/c", "other")),
                      (DatasetSpec("librispeech", split, 4), DatasetSpec("tedlium2", split.split("-")[0], 4)),
                      ("raw", "ratio"))


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "dev")
    return make_config("dev")


def write_responses(config, guard, hyps):
    """hyps(model, i) gives utterance i's hypothesis."""
    for model, dataset in config.tasks:
        if guard and model.family != "whisper":
            continue
        manifest = pd.DataFrame([{"dataset": dataset.corpus, "split": dataset.split, "utt_id": str(i),
                                  "ref": " ".join(WORDS), "n_ref": len(WORDS)} for i in range(dataset.n)])
        target = paths.manifest_path(dataset.corpus, dataset.split)
        target.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_parquet(target, index=False)
        out = paths.responses_path(model.id, dataset.corpus, dataset.split, guard)
        out.parent.mkdir(parents=True, exist_ok=True)
        responses = score_model(manifest, {str(i): hyps(model.id, i) for i in range(dataset.n)}, model.id)
        responses.to_parquet(out, index=False)
        write_json(out.with_suffix(".meta.json"), {"manifest_sha256": experiment.file_hash(target),
                                                   "sha256": experiment.file_hash(out)})


def text(extra):
    return " ".join(WORDS + ["core"] * extra)


def test_frozen_paths_are_unchanged_and_guards_write_elsewhere(config):
    assert paths.hyps_path("w/a", "librispeech", "dev-clean").parts[-3:] == ("hyps", "w__a", "librispeech_dev-clean.jsonl")
    assert paths.hyps_path("w/a", "librispeech", "dev-clean", "loopguard").parts[-3] == "hyps_loopguard"
    assert paths.responses_path("w/a", "x", "y", "fallback").parts[-3] == "responses_fallback"


def test_selection_prefers_the_lowest_mean_wer_and_greedy_on_ties(config):
    write_responses(config, None, lambda m, i: text(30 if i == 0 else 0))
    write_responses(config, "loopguard", lambda m, i: text(1))
    write_responses(config, "fallback", lambda m, i: text(2))
    experiment.run_guard_select(config)
    record = read_json(paths.DATA_DIR / "guards/selection.json")
    assert record["selected"] == "loopguard"
    table = pd.read_csv(paths.DATA_DIR / "guards/table.csv")
    assert set(table.model) == {"w/a", "w/b"} and table.n_loops.sum() > 0
    write_responses(config, "loopguard", lambda m, i: text(30 if i == 0 else 0))
    write_responses(config, "fallback", lambda m, i: text(30 if i == 0 else 0))
    experiment.run_guard_select(config)
    assert read_json(paths.DATA_DIR / "guards/selection.json")["selected"] == "greedy"


def test_guarded_rows_replace_only_whisper(config):
    write_responses(config, None, lambda m, i: text(3))
    write_responses(config, "loopguard", lambda m, i: text(0))
    rows, hashes = experiment.load_responses(config, "loopguard")
    by_model = rows.groupby("model")["ins"].sum()
    assert by_model["w/a"] == by_model["w/b"] == 0 and by_model["o/c"] == 3 * 4 * 2
    assert any("responses_loopguard" in k for k in hashes)


def test_test_decoding_requires_the_matching_dev_selection(config, tmp_path):
    test = make_config("test")
    paths.DATA_DIR = tmp_path / "test"
    good = {"selected": "loopguard", "options": runner.GUARDS, "code_sha256": experiment.guard_code()}
    selection = tmp_path / "selection.json"
    with pytest.raises(ValueError, match="requires --selection"):
        experiment.check_guard_selection(test, "loopguard", None)
    write_json(selection, good)
    experiment.check_guard_selection(test, "loopguard", selection)
    with pytest.raises(ValueError, match="dev selected"):
        experiment.check_guard_selection(test, "fallback", selection)
    write_json(selection, {**good, "code_sha256": {}})
    with pytest.raises(ValueError, match="different guard settings or code"):
        experiment.check_guard_selection(test, "loopguard", selection)
    write_json(selection, good)
    (paths.DATA_DIR / "hyps_fallback").mkdir(parents=True)
    with pytest.raises(ValueError, match="already has"):
        experiment.check_guard_selection(test, "loopguard", selection)


def test_guard_decoding_is_rejected_for_other_families(config):
    with pytest.raises(ValueError, match="not applicable"):
        runner.transcribe(ModelSpec("o/c", "other"), "librispeech", "dev-clean", guard="loopguard")


def test_guard_decodes_each_utterance_alone_with_its_own_seed(tmp_path, monkeypatch):
    import sys
    seeds, seen = [], []
    torch = SimpleNamespace(manual_seed=seeds.append, inference_mode=None,
                            cuda=SimpleNamespace(manual_seed_all=lambda s: None))
    monkeypatch.setitem(sys.modules, "torch", torch)

    class Pipe:
        model = SimpleNamespace(generation_config=SimpleNamespace(is_multilingual=False))

        def __call__(self, audio, batch_size, **options):
            seen.append((len(audio), options["generate_kwargs"]["temperature"]))
            return [{"text": "x"}] * len(audio)

    obj = runner.TransformersRunner.__new__(runner.TransformersRunner)
    obj.pipe, obj.is_whisper = Pipe(), True
    import contextlib
    torch.inference_mode = contextlib.nullcontext
    monkeypatch.setattr(runner.sf, "read", lambda *a, **k: ([0.0], 16000))
    assert obj.transcribe_guarded(tmp_path / "a.wav", "loopguard", 7) == "x"
    assert seeds == [7] and seen[0][0] == 1 and seen[0][1] == tuple(runner.GUARDS["loopguard"]["temperature"])
