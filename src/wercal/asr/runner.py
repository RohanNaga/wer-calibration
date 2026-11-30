"""Frozen ASR adapters and strictly identified, resumable hypothesis caches."""

from __future__ import annotations

import importlib.metadata
import json
import logging
import zlib
from dataclasses import asdict
from pathlib import Path

import soundfile as sf

from wercal.artifacts import exclusive_lock, file_hash, read_json, write_json
from wercal.config import ModelSpec
from wercal.data.audio import audio_path, require_audio
from wercal.data.manifest import load_manifest
from wercal.paths import hyps_path, manifest_path
from wercal.score import load_hyps

LOG = logging.getLogger(__name__)

# Post hoc Whisper-only decoding guards; see docs/experiment_plan.md. None is the frozen greedy decoding.
_TEMPERATURES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
GUARDS = {
    "loopguard": {"temperature": _TEMPERATURES, "compression_ratio_threshold": 1.35},
    "fallback": {"temperature": _TEMPERATURES, "compression_ratio_threshold": 1.35,
                 "logprob_threshold": -1.0, "no_speech_threshold": 0.6},
}


class TransformersRunner:
    def __init__(self, spec: ModelSpec, device: str):
        import torch
        from transformers import pipeline

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use --device cpu for a CPU run")
        self.pipe = pipeline(
            "automatic-speech-recognition", model=spec.id, revision=spec.revision,
            device=device, torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        )
        self.pipe.model.eval()
        self.is_whisper = self.pipe.model.config.model_type == "whisper"
        self.resolved_revision = getattr(self.pipe.model.config, "_commit_hash", spec.revision)

    def transcribe_guarded(self, path: Path, guard: str, seed: int) -> str:
        """One utterance with temperature fallback, seeded by itself so order does not matter."""
        import torch

        if not self.is_whisper:
            raise ValueError("decoding guards apply only to Whisper")
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        return self.transcribe([path], {**GUARDS[guard], "temperature": tuple(GUARDS[guard]["temperature"])})[0]

    def transcribe(self, paths: list[Path], extra_generate_kwargs=None) -> list[str]:
        import torch

        audio = []
        for path in paths:
            samples, rate = sf.read(path, dtype="float32")
            audio.append({"raw": samples, "sampling_rate": rate})
        if self.is_whisper:
            # Timestamp-based long-form decoding handles clips exceeding 30 seconds.
            options = {"return_timestamps": True, "generate_kwargs": {
                "do_sample": False, "num_beams": 1,
            }}
            if getattr(self.pipe.model.generation_config, "is_multilingual", False):
                options["generate_kwargs"]["language"] = "english"
                options["generate_kwargs"]["task"] = "transcribe"
            options["generate_kwargs"].update(extra_generate_kwargs or {})
        else:
            options = {"chunk_length_s": 20, "stride_length_s": 4}
        with torch.inference_mode():
            outputs = self.pipe(audio, batch_size=1, **options)
        return [output["text"] for output in outputs]


class NemoRunner:
    def __init__(self, spec: ModelSpec, device: str):
        import nemo.collections.asr as nemo_asr
        from huggingface_hub import hf_hub_download

        # Download the requested revision explicitly; from_pretrained otherwise follows main.
        checkpoint = hf_hub_download(spec.id, filename=spec.id.rsplit("/", 1)[-1] + ".nemo",
                                     revision=spec.revision)
        self.model = nemo_asr.models.ASRModel.restore_from(checkpoint, map_location=device)
        self.model.eval()
        self.model.freeze()
        self.resolved_revision = Path(checkpoint).parent.name

    def transcribe(self, paths: list[Path]) -> list[str]:
        outputs = self.model.transcribe([str(path) for path in paths], batch_size=1)
        return [output if isinstance(output, str) else output.text for output in outputs]


def create_runner(spec: ModelSpec, device: str):
    return {"transformers": TransformersRunner, "nemo": NemoRunner}[spec.backend](spec, device)


def transcribe(spec: ModelSpec, corpus: str, split: str, *, device: str = "cpu", batch_size: int = 1,
               seed: int = 0, guard: str | None = None) -> Path:
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    if guard is not None and (guard not in GUARDS or spec.family != "whisper"):
        raise ValueError(f"guard {guard!r} is unknown or not applicable to {spec.id}")
    require_audio(corpus, split)
    manifest = load_manifest(corpus, split)
    output = hyps_path(spec.id, corpus, split, guard)
    meta_path = output.with_suffix(".meta.json")
    identity = {"schema": 1, "model": asdict(spec), "manifest_sha256": file_hash(manifest_path(corpus, split)),
                "decoding": "greedy-v1", "seed": seed, "device": device, "batch_size": batch_size}
    if guard is not None:
        identity["decoding"] = {"guard": guard, "version": 1, "options": GUARDS[guard]}
    output.parent.mkdir(parents=True, exist_ok=True)
    # The lock also prevents two accidentally submitted Slurm tasks appending to the same cache.
    lock = output.with_suffix(".lock")
    with exclusive_lock(lock):
        if output.exists() or meta_path.exists():
            if not meta_path.exists() or read_json(meta_path)["identity"] != identity:
                raise ValueError(f"{output}: incompatible cache; choose a new WERCAL_DATA_DIR")
        existing = load_hyps(output) if output.exists() else {}
        if set(existing) - set(manifest.utt_id):
            raise ValueError("hypothesis cache contains ids outside this manifest")
        pending = [uid for uid in manifest.utt_id if uid not in existing]
        if not pending:
            LOG.info("all %d hypotheses already cached", len(existing))
            return output
        import random
        import numpy as np
        import torch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        runner = create_runner(spec, device)
        versions = {}
        for package in ("torch", "transformers", "nemo_toolkit", "datasets", "soundfile"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        write_json(meta_path, {"identity": identity, "resolved_revision": runner.resolved_revision,
                               "versions": versions})
        for offset in range(0, len(pending), batch_size):
            ids = pending[offset:offset + batch_size]
            if guard is None:
                texts = runner.transcribe([audio_path(corpus, split, uid) for uid in ids])
            else:
                texts = [runner.transcribe_guarded(audio_path(corpus, split, uid), guard,
                                                   seed + zlib.crc32(uid.encode())) for uid in ids]
            if len(texts) != len(ids) or any(not isinstance(text, str) for text in texts):
                raise ValueError("ASR backend returned an invalid batch")
            # Atomically replace the cache after each batch: a killed job cannot leave partial JSON.
            existing.update(zip(ids, texts))
            temporary = output.with_suffix(".tmp.jsonl")
            with temporary.open("w", encoding="utf-8") as stream:
                for uid, text in existing.items():
                    stream.write(json.dumps({"utt_id": uid, "hyp": text}, ensure_ascii=False) + "\n")
            temporary.replace(output)
            LOG.info("%s %s/%s: %d/%d utterances", spec.id, corpus, split, len(existing), len(manifest))
    return output
