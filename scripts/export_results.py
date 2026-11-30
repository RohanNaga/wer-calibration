"""Copy the shareable results from the local data directory into results/. Writes no transcripts or audio.

    python scripts/export_results.py --data data/aws/wercal-data

Large tables are gzipped with a fixed timestamp, so re-exporting unchanged data gives identical files.
"""

import argparse
import gzip
import json
import shutil
from pathlib import Path

import pandas as pd

RUNS = {"dev": ("expanded_dev-bd8dcc15eb86", "configs/expanded_dev.json"),
        "test": ("final_test-7324cc37d408", "configs/final_test.json")}
COUNTS = ["model", "dataset", "split", "utt_id", "n_ref", "sub", "del", "ins"]
SKIP = {"discrimination/items.csv", "extras_reg0.3/predictions_all_pools.csv",
        "extras_reg0.3_capins/predictions_all_pools.csv"}  # 10 to 50 MB each; rebuilt by the stages
GZIP_ABOVE = 200_000  # bytes


def write(target, content):
    target.parent.mkdir(parents=True, exist_ok=True)
    if len(content) > GZIP_ABOVE:
        target.with_name(target.name + ".gz").write_bytes(gzip.compress(content, mtime=0))
    else:
        target.write_bytes(content)


def counts(root, config, guard=None):
    """Per-utterance error counts in the order the evaluation reads them (config task order)."""
    frames = []
    for model in config["models"]:
        for data in config["datasets"]:
            folder = "responses_fallback" if guard and model["family"] == "whisper" else "responses"
            name = model["id"].replace("/", "__")
            frames.append(pd.read_parquet(root / folder / f"{data['corpus']}_{data['split']}" / f"{name}.parquet"))
    return pd.concat(frames, ignore_index=True)[COUNTS]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/aws/wercal-data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    for split, (folder, config) in RUNS.items():
        root, out = args.data / folder, args.out / split
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        config = json.loads(Path(config).read_text(encoding="utf-8"))
        for label, guard in (("counts", None), ("counts_guarded", "fallback")):
            counts(root, config, guard).to_parquet(out / f"{label}.parquet", index=False, compression="zstd")
        for path in sorted(root.rglob("*")):
            name = path.relative_to(root).as_posix()
            if path.suffix in {".csv", ".json"} and name not in SKIP and path.parts[len(root.parts)] not in {
                    "responses", "responses_fallback", "hyps", "hyps_fallback", "manifests", "draws", "audio"} \
                    and not name.startswith(("responses", "hyps", "cross_corpus/draws")):
                write(out / name, path.read_bytes().replace(b"\r\n", b"\n"))
        draws = sorted((root / "cross_corpus/draws").glob("*.csv"))
        if draws:
            table = pd.concat([pd.read_csv(p) for p in draws])
            write(out / "cross_corpus/refit_draws.csv", table.to_csv(index=False, lineterminator="\n").encode())
        print(split, sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) // 1024, "KB")


if __name__ == "__main__":
    main()
