# Handoff: cross-corpus replication

Status on 2026-11-30. Start here. The full record, with every protocol and result in order, is
[docs/experiment_plan.md](docs/experiment_plan.md). Saved tables are described in [results/README.md](results/README.md).

## What this branch is

A complete run of the project's question on 8 frozen recognizers, 5 test conditions and 500 utterances per condition:
**can other recognizers' results (anchors) predict a held-out recognizer's WER on another dataset?** No recognizer is
trained. It is a separate experiment from the 5-recognizer one in the team report. They use different recognizers,
samples and IRT forms, so **never put their numbers in one table without labelling which is which.**

| | Team report | This branch |
|---|---|---|
| Recognizers | Whisper tiny.en, small.en; wav2vec 2.0 base, large LV-60; Parakeet CTC | Whisper base.en, small.en, large-v3-turbo; wav2vec 2.0 base, large LV-60; HuBERT large; Parakeet CTC, TDT v2 |
| Anchors per prediction | 4 | 7 |
| Conditions | LibriSpeech clean and other, TED-LIUM 2, AMI headset | The same, plus AMI far-field (same segments as headset) |
| Test utterances | 256 per condition, seed 751 | 500 per condition, seed 0 |
| Predictions | 50 (cross-corpus pairs) | 128 (cross-corpus pairs); 160 in the original frozen design |
| 2D IRT | Condition offset, one free loading per utterance | No offset, two free loadings per utterance |

## Main results

Mean absolute error in WER points, test, 128 cross-corpus predictions:

| Target | raw | target mean | ratio | 1D IRT | 2D IRT |
|---|---|---|---|---|---|
| All | 27.00 | 5.90 | 5.58 | 5.26 | 4.68 |
| AMI headset | 19.82 | 10.13 | 8.39 | 7.93 | 7.25 |
| AMI far-field | 50.00 | 14.07 | 14.98 | 11.68 | 12.01 |
| Other | 22.25 | 2.18 | 1.92 | 2.54 | 1.71 |
| All, own family removed from the anchors | 27.00 | 6.49 | 6.53 | 5.88 | 5.48 |
| All, Whisper loops suppressed | 23.79 | 5.95 | 5.60 | 5.22 | 3.51 |

| Claim | Status |
|---|---|
| Anchors predict far better than raw source WER | **Supported.** Ratio vs raw: 8/8 recognizers, p = 0.008, also with own-family anchors removed |
| One calibrated method is best | **Not established.** 2D vs target mean p = 0.33, 2D vs ratio p = 0.36, ratio vs target mean p = 0.85 |
| 2D beats ratio for these recognizers on other speech | **Suggestive.** Resampling speakers, talks and meetings: gain 0.21 to 1.53. Not for new recognizers: -1.19 to 2.65 |
| Which utterances failed helps on meetings (2D vs 1D) | **Not established.** 9.63 vs 9.80, p = 0.91. With loops suppressed 6.79 vs 9.63, p = 0.09 |
| A condition offset, a free discrimination, or other insertion models help | **No clear gain** |
| Several source datasets help | **Suggestive, post hoc.** Ratio 5.59 to 3.73, p = 0.008 (20-pair design) |
| The second 2D dimension means noise robustness | **Not supported.** It separates LibriSpeech-only CTC models from the rest, so decoder type and training data are confounded |

Three things to know before writing any of this up:

1. **1D IRT uses only a held-out recognizer's error totals on the source.** Moving the same errors to other utterances
   leaves its prediction unchanged (tested in `tests/test_handoff.py`). Only 2D uses which utterances failed.
2. **Whisper repetition loops change rankings.** They are rare but huge: one clip adds 12 WER points to a far-field score.
   `results/*/counts_guarded.parquet` has the loop-suppressed counts.
3. **2D models with a condition offset have several optima.** Frozen `irt2d` is stable across 8 starts. `irt2d_c` and
   `irt2d_r` are not: on a 5-recognizer pool, `irt2d_r` MAE ranges from 3.92 to 5.85 by start. Try several starts and keep
   the lowest objective. The scored numbers here use one fixed start, as the protocol required.

## Reproduce it (CPU only, no audio)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -m "not network"                               # offline tests
python scripts/reproduce.py --split test --jobs 8     # refits everything below from the saved counts
python scripts/checks/cross_corpus.py test --jobs 8   # the same results from separately written code
python scripts/checks/new_family.py                   # own-family-removed and AMI tables
python scripts/checks/optimizer_starts.py             # how far predictions move between starts
```

Transcripts and audio are not in the repository. Rerunning inference needs a GPU (see the plan, or `aws/run.sh`).
The test stages refuse to score a second time, and test needs `--allow-test` and a dev `selection.json`.

## What was planned and what was post hoc

- **Planned and frozen before test:** raw, ratio, 1D and 2D IRT, ridge 0.3 (frozen in `9ad9477`, test run recorded in `4d02e2e`).
- **Post hoc, designed after test results were seen:** everything else, including the target mean baseline, the
  cross-corpus table, the loop checks, the offset and discrimination models, multi-source and the new-family table.
  Their protocols were written before the fits, but they are not committed separately, so git does not timestamp them.
- The test data have been looked at many times. **Nothing new can be confirmed on them.**

## Known issues

- **AMI sampling key.** It drops the meeting ID by mistake (`src/wercal/data/manifest.py`). Headset and far-field still
  pair, and no keys collide. It is kept on purpose: changing it changes every sampled AMI segment.
- **AMI test has 4 meeting series**, so grouped intervals are crude. Two anonymous TED speaker labels (13 of 500
  utterances) are resampled as their own groups.
- **Eight recognizers** from four related families. The smallest possible sign-flip p is 0.0078.
- Not recomputed with separate code: the 200 refit draws behind the 2D grouped intervals. The separate checks of the
  extra, loop and guard analyses were run but not kept as scripts.
- Delta was never used for results. `delta/` and its docs describe an untested path. Runs used one AWS GPU instance.

## Who did what

- Data loading, sampling, normalization and scoring: Rohan (already on `main`). Small changes on this branch.
- Everything else here: committed by Furi, written with AI assistance (Claude Code; see the commit trailers). Any use in
  the report needs that added to its AI acknowledgment.
- **Code for the 5-recognizer experiment is not on the remote**, so this branch may duplicate work by other teammates.
  Its authors are not recorded here, and nothing on this branch should be read as replacing it.

## Needed from the team

1. Push the 5-recognizer code, or share it, so the two can be compared: sampling, checkpoints, held-out rule, IRT
   optimizer and number of starts, and how Whisper loops were handled.
2. Agree which experiment each number in the report and slides comes from.
3. Decide whether 2D is a main result, and how to present the post hoc results.
4. Agree on credit for overlapping work.
5. Review and merge: suggested order is `irt/counts.py`, `eval/cross_dataset.py`, `eval/cross_corpus.py`, `experiment.py`.
   `main` files changed: `README.md`, `pyproject.toml`, `.gitignore`, `data/corpora.py`, `data/manifest.py`, `paths.py`,
   `score.py`, `tests/test_pipeline.py`.

## Commit IDs

Before the first push, on 2026-11-30, the commits were rewritten to use a GitHub no-reply address and to remove a Delta
login and a local path from two docs. Code, results, names, dates and messages did not change, but every ID did. The
`provenance.json` files in `results/` still cite the old IDs. Commit dates are from the local repository: GitHub only
shows when the branch was pushed, so it does not independently confirm that the freeze came before the test run.

| Old ID | ID on this branch | Commit |
|---|---|---|
| `ba879cb` | `65128fb` | add ASR runners, IRT calibration, evaluation harness and Delta jobs |
| `07183d8` | `8c50950` | add AWS launcher, analysis stage and expanded experiment plan |
| `9d4c3b1` | `ecc0a7f` | aws/run.sh: keep pgrep from matching its own command line |
| `8dec160` | `a74bd43` | irt: raise L-BFGS iteration cap so weakly regularized fits converge |
| `c94fe81` | `9ad9477` | freeze P3 settings: IRT regularization 0.3, record P1/P2 dev results |
| `f76023a` | `4d02e2e` | add capped-insertion sensitivity check; record P4 test results |
| `f0305c5` | `c648548` | add post hoc analyses: extras, insertion models, Whisper loop guards, discrimination-only IRT |
| `89d9ebb` | `82c486b` | add cross-corpus comparison: condition offset IRT and grouped resampling |
| `8c7fe17` | `10082b4` | manifest: make the AMI key's control character visible |
| `05ed4b3` | `9cbb26a` | add result tables, reproduction script and separately written checks |
| `4be4e1f` | `d110d6d` | add HANDOFF.md, bring the plan up to date, archive the November 13 drafts |

## Where things are

| Path | What |
|---|---|
| `docs/experiment_plan.md` | Every protocol, run record and result, in order |
| `results/` | Per-utterance error counts and all result tables |
| `scripts/reproduce.py`, `scripts/checks/` | Reproduction, and separately written checks |
| `scripts/export_results.py` | Rebuilds `results/` from a local data directory |
| `src/wercal/asr/` | Recognizer runners, decoding guards |
| `src/wercal/irt/` | `counts` (frozen 1D and 2D), `offset`, `discrimination`, `insertions` |
| `src/wercal/eval/` | `cross_dataset` (frozen), `cross_corpus`, `extras`, `loops`, `discrimination`, `analysis` |
| `src/wercal/experiment.py` | All stages, one CLI |
| `aws/`, `delta/` | Cluster launchers (only AWS was used) |
| `docs/archive/` | November 13 drafts, superseded |
