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

## P1 and P2 run record (2026-11-25)

- g5.2xlarge and g6.2xlarge had no capacity in us-east-1a, so both runs used g4dn.2xlarge
  (T4 16 GB, fp16). P1 took 4 minutes. P2 took 1 h 39 min (16:35 to 18:14 UTC): 40/40 tasks with
  500 hypotheses each, no skipped folds.
- Results (no audio) are copied to `data/aws/wercal-data/` (gitignored). The staged audio stays on
  the instance volume.
- Empty hypotheses: at most 64/500 per file, all from CTC models on short AMI segments. Not
  degenerate output.

P2 dev WER (%):

| Model | LS clean | LS other | TED | AMI IHM | AMI SDM |
|---|---|---|---|---|---|
| parakeet-tdt-0.6b-v2 | 1.8 | 2.7 | 3.2 | 10.2 | 23.5 |
| whisper-large-v3-turbo | 2.0 | 3.4 | 4.0 | 16.2 | 30.2 |
| parakeet-ctc-0.6b | 2.0 | 3.1 | 3.8 | 16.4 | 37.3 |
| whisper-small.en | 2.8 | 5.8 | 4.6 | 20.2 | 54.1 |
| whisper-base.en | 4.0 | 9.5 | 5.0 | 22.9 | 60.8 |
| wav2vec2-large-960h-lv60-self | 1.9 | 3.2 | 7.7 | 30.6 | 54.5 |
| hubert-large-ls960-ft | 2.1 | 3.7 | 9.4 | 32.6 | 53.9 |
| wav2vec2-base-960h | 3.2 | 8.2 | 13.8 | 39.4 | 65.1 |

Regularization sweep on dev (MAE in pp over 160 predictions; raw 21.85 and ratio 5.10 throughout).
0.1 and 0.03 needed the L-BFGS iteration cap raised from 2,000 to 20,000:

| Regularization | 0.03 | 0.1 | 0.3 | 1 | 3 |
|---|---|---|---|---|---|
| 1D IRT | 4.29 | 4.25 | 4.32 | 4.96 | 7.29 |
| 2D IRT | 4.09 | 3.78 | 3.77 | 4.18 | 5.25 |

Family ablations at regularization 0.3 (MAE in pp; `evaluation_ablations_reg0.3/`):

| References | Ratio | 1D IRT | 2D IRT |
|---|---|---|---|
| all | 5.10 | 4.32 | 3.77 |
| drop HuBERT | 5.14 | 4.50 | 4.09 |
| drop Parakeet | 5.20 | 4.34 | 4.10 |
| drop wav2vec2 | 5.28 | 4.92 | 4.65 |
| drop Whisper | 5.66 | 4.33 | 4.75 |

These dev numbers are slightly optimistic, because regularization was chosen on the same folds.
P4 is the unbiased comparison.

## Decisions frozen in P3 (2026-11-26)

- Methods reported: raw, ratio, 1D IRT, 2D IRT.
- IRT regularization: **0.3**, set in `configs/final_test.json`. It ties 0.1 on mean error, has
  the lower 90th-percentile error (10.08 vs 10.46 pp for 2D), and converges within the original
  iteration cap. P4 `analyze` also uses 0.3; the P2 `analysis/` outputs used 1.0.
- 2D IRT: proposed as a main result, because it was best on dev overall and in 4 of 5 reference
  pools. Team to confirm. Its axes stay descriptive (Q4).
- Model list: all 8 checkpoints. None failed or produced degenerate output.
- Utterance filters: `min_words=1`, unchanged.

## P4 final test record (2026-11-26)

- Ran on g4dn.2xlarge with the frozen settings: 1 h 14 min (16:26 to 17:40 UTC), 40/40 tasks with
  500 hypotheses each, no skipped folds. Results are in
  `data/aws/wercal-data/final_test-7324cc37d408/` (gitignored).

P4 test WER (%):

| Model | LS clean | LS other | TED | AMI IHM | AMI SDM |
|---|---|---|---|---|---|
| parakeet-tdt-0.6b-v2 | 2.0 | 3.2 | 3.6 | 10.4 | 27.6 |
| parakeet-ctc-0.6b | 2.2 | 3.7 | 4.1 | 15.8 | 40.7 |
| whisper-large-v3-turbo | 2.2 | 3.9 | 4.0 | 17.0 | 47.1 |
| whisper-base.en | 4.1 | 11.9 | 5.1 | 20.2 | 74.5 |
| whisper-small.en | 3.0 | 6.7 | 5.8 | 27.1 | 58.0 |
| wav2vec2-large-960h-lv60-self | 2.0 | 3.6 | 7.6 | 31.5 | 58.6 |
| hubert-large-ls960-ft | 2.1 | 4.0 | 8.7 | 34.8 | 60.8 |
| wav2vec2-base-960h | 3.5 | 8.2 | 12.7 | 41.0 | 71.9 |

Main result (MAE in pp over 160 predictions, regularization 0.3):

| Method | Dev | Test | Test median | Test p90 |
|---|---|---|---|---|
| raw | 21.85 | 24.92 | 24.01 | 56.64 |
| ratio | 5.10 | 5.59 | 2.06 | 16.09 |
| 1D IRT | 4.32 | 4.97 | 2.28 | 14.45 |
| 2D IRT | 3.77 | 4.70 | 2.22 | 12.31 |

Test family ablations (MAE in pp): ratio 5.59 to 5.98, 1D IRT 4.97 to 5.95, 2D IRT 4.70 to 5.56.
2D IRT is best in every pool. Ratio beats 1D IRT only when wav2vec2 is dropped (5.78 vs 5.95).

### Whisper repetition loops and the capped-insertion check (post hoc)

Under greedy decoding, Whisper sometimes loops on short noisy AMI segments. For example,
whisper-large-v3-turbo output "core" 444 times for the 4-word segment
`AMI_EN2002c_sdm_MEE073_0147353_0147533`. That one segment adds about 12.7 pp to its SDM test
WER, and it explains whisper-small.en scoring worse than whisper-base.en on AMI IHM test.
Utterances with insertions above `2 * n_ref + 5`:

| | whisper-small.en | whisper-base.en | whisper-large-v3-turbo | Other models |
|---|---|---|---|---|
| Dev | 12 | 7 | 0 | 0 to 1 |
| Test | 21 | 16 | 6 | 2 to 6 |

The frozen results above are the main numbers. As a labelled sensitivity check,
`evaluate --cap-insertions` limits each utterance's insertions to its reference length, so one
utterance contributes at most 2 x `n_ref` errors. It writes `evaluation*_capins/`, and the
provenance records the capped rows per model: 18 to 57 per model, mostly 1-word segments with 2
insertions. With the cap, AMI test WER becomes 16.2 / 32.5 for whisper-large-v3-turbo and
17.0 / 36.9 for whisper-small.en (IHM / SDM).

| Method | Dev capped | Test capped | Test capped median | Test capped p90 |
|---|---|---|---|---|
| raw | 19.22 | 20.72 | 15.98 | 49.30 |
| ratio | 4.79 | 5.03 | 2.11 | 12.85 |
| 1D IRT | 4.08 | 4.56 | 2.47 | 10.59 |
| 2D IRT | 2.86 | 3.20 | 1.61 | 8.83 |

The ranking is unchanged, and 2D IRT's margin over ratio grows from 0.9 to 1.8 pp. The cap was
chosen after seeing test results, so it is a robustness check, not a replacement result.

## Reporting limits

- Folds share models and domains, so they are not independent. Report MAE with per-fold
  results, not significance tests.
- Ability-to-proxy correlations use 8 models. They are descriptive, and 2D axes can rotate or
  flip sign.
- Hub datasets are not revision-pinned. Keep the manifests and the staged audio from each run.
