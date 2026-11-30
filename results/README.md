# Result tables

Built by `scripts/export_results.py` from the local run directory. There are no transcripts and no audio here: the corpora
have their own licenses, and only error counts are needed to rerun the analysis. Files above 200 KB are gzipped.

`dev/` comes from `configs/expanded_dev.json`, `test/` from `configs/final_test.json` (8 recognizers x 5 domains x 500
utterances each).

| Path (in `dev/` or `test/`) | What |
|---|---|
| `counts.parquet` | model, dataset, split, utt_id, n_ref, sub, del, ins. Greedy decoding |
| `counts_guarded.parquet` | The same, with Whisper decoded again with the loop guard (`fallback`) |
| `evaluation*/` | Frozen methods, 20 pairs. `_reg*` is the ridge sweep, `_ablations` removes a family, `_capins` caps insertions, `_fallback` uses the guarded counts. Dev `evaluation/` uses ridge 1.0; the frozen one is `evaluation_reg0.3/` |
| `cross_corpus/` | 16 cross-corpus pairs: predictions, summary, comparisons. Dev also has the ridge `candidates` and `selection.json`; test has the sensitivity runs and the grouped resampling |
| `extras_reg0.3*/` | Pool size, source size, multi-source, MER, pairwise order, assumption checks |
| `discrimination/`, `loops/`, `guards/` | Discrimination-only IRT, insertion models, decoding-guard choice |
| `analysis/` | Score consistency, abilities and proxy correlations. Dev uses ridge 1.0 |
| `models.json`, `experiment.json` | Resolved checkpoint revisions, configuration |

`diagnostics/optimizer_starts_*.csv.gz` has the 2D fits from 8 starts (dev, test, and a report-like pool of 5 recognizers
on test). These were not used to select anything.

Not included, because of size (rebuilt by the stages): `extras*/predictions_all_pools.csv` and
`discrimination/items.csv`.

Method names: `raw`, `refmean` (target anchor mean), `ratio`, `loglog`, `irt1d`, `irt2d` (frozen), `irt1d_a`
(discrimination only), `irt1d_c` and `irt2d_c` (with a condition offset), `irt2d_r` (offset and one loading per utterance).
Error columns are in WER percentage points.
