"""Stage only selected audio as mono 16 kHz WAV before allocating a GPU."""

from __future__ import annotations

import io
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from wercal.artifacts import file_hash, fingerprint, read_json, write_json
from wercal.data.corpora import CORPORA, stream_split
from wercal.data.manifest import load_manifest
from wercal.normalize import normalize
from wercal.paths import manifest_path


def audio_dir(corpus: str, split: str) -> Path:
    from wercal import paths
    return paths.DATA_DIR / "audio" / f"{corpus}_{split}"


def audio_path(corpus: str, split: str, utt_id: str) -> Path:
    return audio_dir(corpus, split) / f"{fingerprint(utt_id)}.wav"


def prepare_audio(corpus: str, split: str) -> None:
    manifest = load_manifest(corpus, split)
    identity = {"manifest_sha256": file_hash(manifest_path(corpus, split)), "sample_rate": 16000}
    marker = audio_dir(corpus, split) / "complete.json"
    if marker.exists() and read_json(marker) == identity:
        if all(audio_path(corpus, split, uid).exists() for uid in manifest.utt_id):
            return
    refs = manifest.set_index("utt_id")["ref"].to_dict()
    wanted = set(refs)
    seen = set()
    id_col = CORPORA[corpus][2]
    audio_dir(corpus, split).mkdir(parents=True, exist_ok=True)
    # Audio(decode=False) bypasses both legacy librosa and newer TorchCodec requirements.
    for example in stream_split(corpus, split):
        uid = str(example[id_col])
        if uid not in wanted:
            continue
        if uid in seen:
            raise ValueError(f"duplicate audio id: {uid}")
        if normalize(example["text"]) != refs[uid]:
            raise ValueError(f"source transcript changed since manifest creation: {uid}")
        raw = example["audio"]
        source = io.BytesIO(raw["bytes"]) if raw.get("bytes") is not None else raw["path"]
        waveform, rate = sf.read(source, dtype="float32", always_2d=True)
        waveform = waveform.mean(axis=1)
        if not len(waveform) or not np.isfinite(waveform).all():
            raise ValueError(f"empty or nonfinite audio: {uid}")
        if rate != 16000:
            divisor = math.gcd(rate, 16000)
            waveform = resample_poly(waveform, 16000 // divisor, rate // divisor)
        out = audio_path(corpus, split, uid)
        temporary = out.with_suffix(".tmp.wav")
        sf.write(temporary, waveform, 16000, subtype="FLOAT")
        os.replace(temporary, out)
        seen.add(uid)
        if seen == wanted:
            break
    if seen != wanted:
        raise ValueError(f"{corpus}/{split}: {len(wanted - seen)} manifest clips not found")
    write_json(marker, identity)


def require_audio(corpus: str, split: str) -> None:
    marker = audio_dir(corpus, split) / "complete.json"
    expected = {"manifest_sha256": file_hash(manifest_path(corpus, split)), "sample_rate": 16000}
    if not marker.exists() or read_json(marker) != expected:
        raise ValueError(f"audio is not prepared for {corpus}/{split}; run prepare first")
