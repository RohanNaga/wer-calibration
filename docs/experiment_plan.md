# Experiment plan

The goal is to get real-data results for the final report. Delta's first submission never ran,
so the experiments run on a single AWS GPU instance with `aws/run.sh`. It runs the same stages
as the Delta scripts.

## Questions and the output that answers each

| # | Question (from the proposal and checkpoint) | Output |
|---|---|---|
| Q1 | Does calibration predict a held-out model's target WER better than raw source WER? Compare raw, ratio, 1D IRT and 2D IRT. | `evaluation/summary.csv`, `evaluation/predictions.csv` |
| Q2 | Does the answer depend on which models are references? | `evaluation_ablations/` (drop each family in turn) |
| Q3 | Does a model receive a similar adjusted score on every dataset? | `analysis/score_consistency.csv` |
| Q4 | Do the latent dimensions track interpretable conditions, such as noise or far-field robustness? | `analysis/irt_abilities.csv`, `irt_items_by_domain.csv`, `ability_proxy_correlations.csv` |
| Q5 | How sensitive is IRT to its regularization? | `evaluate --regularization {0.3,1,3}` writes `evaluation_reg*/` without re-running inference |

## Phases

| Phase | Config | Models x domains x utterances | Tasks | Purpose |
|---|---|---|---|---|
| P0 | none | none | none | Instance setup, CUDA and NeMo checks, offline tests, synthetic smoke run |
| P1 | `pilot_dev.json` | 3 x 2 x 100 | 6 | First real WER matrix; checks the end-to-end path |
| P2 | `expanded_dev.json` | 8 x 5 x 500 | 40 | Main development results: Q1 to Q5 |
| P3 | none | none | none | Freeze settings on dev: methods, regularization, model list, whether to report 2D |
| P4 | `final_test.json` | 8 x 5 x 500 | 40 | Final numbers on test partitions; needs `--allow-test` |

Do not inspect P4 outputs until P3 decisions are written down in this file.

### Models (P2 and P4)

| Family | Checkpoints |
|---|---|
| Whisper | `whisper-base.en`, `whisper-small.en`, `whisper-large-v3-turbo` |
| wav2vec 2.0 | `wav2vec2-base-960h`, `wav2vec2-large-960h-lv60-self` |
| HuBERT | `hubert-large-ls960-ft` |
| Parakeet (NeMo) | `parakeet-tdt-0.6b-v2`, `parakeet-ctc-0.6b` |

With 8 models, each held-out fold keeps 7 references, and every family ablation still keeps at
least 4. The pool mixes models trained only on LibriSpeech (wav2vec2, HuBERT) with models
trained on broad data (Whisper, Parakeet). Their domain sensitivities should differ, which is the
case where the ratio assumption may fail and IRT may help. The checkpoint's earlier 5-model pool
left only 2 references in some family ablations.

### Domains (P2; P4 uses the matching test splits)

| Domain | Source rows | Scorable* | Sampled | Approx. audio sampled |
|---|---|---|---|---|
| LibriSpeech dev-clean | 2,703 | 2,703 | 500 | 1.0 h |
| LibriSpeech dev-other | 2,864 | 2,864 | 500 | 0.9 h |
| TED-LIUM 2 dev | 591 | 507 | 500 | 1.6 h |
| AMI IHM dev (headset) | 13,098 | 12,207 | 500 | 0.35 h |
| AMI SDM dev (far-field) | 13,098 | 12,207 | 500 | 0.35 h |

*Excludes TED-LIUM `ignore_time_segment_in_scoring` rows and references that are empty after
normalization. Counts come from the Hub parquet files and were checked on 2026-11-25.

- TED-LIUM dev has only 507 scorable utterances, so `n=500` is effectively the whole split. The
  test split has 1,155.
- AMI SDM was added because the abstract asks whether dimensions reflect noise robustness. IHM
  and SDM contain the same 13,098 segments, so the manifests are sampled by meeting, speaker and
  time, ignoring the microphone field of the id. The SDM sample is then the same 500 segments as
  the IHM sample, recorded far-field: a paired acoustic contrast with fixed content.
- AMI segments are short (about 2.5 s on average), and many have 1 or 2 words. WER uses total
  counts, so they carry little weight, but they are still IRT items. Report the word-length
  distribution with the WER table.

## Compute and cost estimate

- **Data preparation:** each split is scanned twice (manifest, then audio). That streams about
  3.9 GB of dev parquet, mostly AMI, twice: 10 to 20 minutes on EC2.
- **Model checkpoints:** about 12 GB in `HF_HOME`.
- **Inference:** about 4.2 h of audio per model, 34 h in total. On an A10G at fp16, the CTC
  models need a few minutes each, Whisper large-v3-turbo roughly 10 to 15 minutes, and the rest
  less. Roughly 1 to 1.5 GPU-hours for P2, and the same for P4.
- **Evaluation:** CPU only, minutes. 2D IRT is fitted once per fold and domain pair.
- **Instance:** g5.2xlarge (A10G 24 GB, $1.212/h, on demand). Setup plus P1, P2 and P4 is about
  4 to 5 instance-hours, roughly $6, plus about $0.40/day for the stopped 150 GB disk. Fallbacks
  if g5 capacity is unavailable: g6.2xlarge (L4 24 GB) or g4dn.2xlarge (T4 16 GB). All of these
  models fit in 16 GB at fp16.

## Run commands (on the instance)

```bash
bash aws/run.sh setup
bash aws/run.sh smoke
bash aws/run.sh run configs/pilot_dev.json          # P1
bash aws/run.sh status
SHUTDOWN=1 bash aws/run.sh run configs/expanded_dev.json   # P2, stops the instance when done
# After P2, on the instance:
for r in 0.3 3; do .venv-hf/bin/python -m wercal.experiment --config configs/expanded_dev.json evaluate --regularization $r; done
```

## Decisions to freeze in P3 (fill in before P4)

- Methods reported:
- IRT regularization:
- Report 2D IRT as a main result or as exploratory:
- Model list (drop any checkpoint that failed or produced degenerate output, and say why):
- Utterance filters (keep `min_words=1` unless dev shows a problem):

## Reporting limits

- Folds share models and domains, so they are not independent. Report MAE with per-fold
  results, not significance tests.
- Ability-to-proxy correlations use 8 models. They are descriptive, and 2D axes can rotate or
  flip sign.
- Hub datasets are not revision-pinned. Keep the manifests and the staged audio from each run.
