import argparse
import re
from itertools import islice

import pandas as pd

from wercal.data.corpora import CORPORA, stream_split
from wercal.normalize import normalize
from wercal.paths import manifest_path


def pairing_key(corpus, utt_id):
    # AMI ids embed the microphone (H00..H03 or sdm); drop it so IHM and SDM sample the same segments.
    # Known quirk, kept on purpose: the replacement is the control character \x01 where the backreference \1 was meant,
    # so the meeting id is dropped too and AMI sorts by speaker and time. IHM and SDM still pair, and no keys collide.
    # Changing it would change every sampled AMI segment, so the published results could not be rebuilt.
    return re.sub(r"^(AMI_[^_]+)_[^_]+_", "\x01_", utt_id) if corpus.startswith("ami") else utt_id


def build_manifest(corpus, split, n, seed=0, min_words=1, max_rows=None):
    if n <= 0 or (max_rows is not None and max_rows <= 0):
        raise ValueError("n and max_rows must be positive")
    id_col, rows=CORPORA[corpus][2], []
    for ex in islice(stream_split(corpus, split), max_rows):
        ref=normalize(ex["text"])
        if "ignore_time_segment_in_scoring" not in ex["text"] and len(ref.split()) >= min_words:
            rows.append({"dataset": corpus, "split": split, "utt_id": str(ex[id_col]), "ref_raw": ex["text"], "ref": ref, "n_ref": len(ref.split())})
    if not rows:
        raise ValueError(f"{corpus}/{split}: no scorable utterances found")
    pool=pd.DataFrame(rows)
    pool["key"]=[pairing_key(corpus, u) for u in pool.utt_id]
    if pool.utt_id.duplicated().any() or pool.key.duplicated().any():
        raise ValueError(f"{corpus}/{split}: duplicate utterance ids in source data")
    pool=pool.sort_values("key", ignore_index=True).drop(columns="key")
    return pool.sample(n=min(n, len(pool)), random_state=seed).sort_values("utt_id", ignore_index=True)


def load_manifest(corpus, split):
    return pd.read_parquet(manifest_path(corpus, split))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-words", type=int, default=1)
    p.add_argument("--max-rows", type=int)
    a=p.parse_args()
    df=build_manifest(a.corpus, a.split, a.n, a.seed, a.min_words, a.max_rows)
    out=manifest_path(a.corpus, a.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{a.corpus}/{a.split}: {len(df)} utterances, {df.n_ref.sum()} words")
