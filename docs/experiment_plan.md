# Experiment plan

For the current summary, start with [HANDOFF.md](../HANDOFF.md). This file is the full record, in the order things
were planned and run.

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
  and SDM contain the same 13,098 segments, so the manifests are sampled by speaker and time,
  ignoring the microphone field of the id. (Correction, 2026-11-30: this said "meeting, speaker and
  time", but the sampling key drops the meeting by mistake. See `data/manifest.py`. The pairing holds.) The SDM sample is then the same 500 segments as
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
- Empty hypotheses: at most 64/500 per file on dev (100/500 on test). Nearly all come from CTC
  models on AMI segments with a median reference length of 1 word; parakeet-tdt has up to 6.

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
- Model list: all 8 checkpoints; every task completed. Correction (2026-11-29): this entry first
  said none produced degenerate output, but insertions had not been checked at the freeze. Whisper
  repetition loops were already present on dev (whisper-base.en SDM: one utterance adds 7.5 pp).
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
`AMI_EN2002c_sdm_MEE073_0147353_0147533`. That one segment adds about 12.0 pp to its SDM test
WER, and it explains whisper-small.en scoring worse than whisper-base.en on AMI IHM test.
Utterances with insertions above `2 * n_ref + 5`:

| | whisper-small.en | whisper-base.en | whisper-large-v3-turbo | Other models |
|---|---|---|---|---|
| Dev | 12 | 7 | 0 | 0 to 1 |
| Test | 21 | 16 | 6 | 2 to 6 |

The frozen results above are the main numbers. As a labelled sensitivity check,
`evaluate --cap-insertions` limits each utterance's insertions to its reference length, so one
utterance contributes at most 2 x `n_ref` errors. It writes `evaluation*_capins/`, and the
provenance records the capped rows per model: 18 to 57 per model. About 70% are 1-word
references, and a quarter to a third are 1-word references with exactly 2 insertions. With the cap, AMI test WER becomes 16.2 / 32.5 for whisper-large-v3-turbo and
17.0 / 36.9 for whisper-small.en (IHM / SDM).

| Method | Dev capped | Test capped | Test capped median | Test capped p90 |
|---|---|---|---|---|
| raw | 19.22 | 20.72 | 15.98 | 49.30 |
| ratio | 4.79 | 5.03 | 2.11 | 12.85 |
| 1D IRT | 4.08 | 4.56 | 2.47 | 10.59 |
| 2D IRT | 2.86 | 3.20 | 1.61 | 8.83 |

The ranking is unchanged, and 2D IRT's margin over ratio grows from 0.9 to 1.8 pp. The cap was
chosen after seeing test results, so it is a robustness check, not a replacement result. The cap
also changes the target WER being predicted, so capped and uncapped MAE are not directly comparable.

### Uncertainty and stronger baselines (post hoc, 2026-11-29)

Raw WER is a weak baseline. `refmean` ignores the held-out model and predicts the reference mean
target WER; `loglog` regresses log target WER on log source WER over the 7 references.

| MAE (pp) | refmean | ratio | loglog | 1D IRT | 2D IRT |
|---|---|---|---|---|---|
| Dev | 6.07 | 5.10 | 4.73 | 4.32 | 3.77 |
| Test | 6.11 | 5.59 | 4.94 | 4.97 | 4.70 |
| Test, capped | 6.18 | 5.03 | 4.51 | 4.56 | 3.20 |

Test differences with a 95% bootstrap over the 8 models (gain of 2D IRT, in pp), the number of
models improved, and an exact sign-flip p-value, unadjusted for multiple comparisons:

| Comparison | Test | Test, capped |
|---|---|---|
| ratio vs 2D IRT | 0.89 [-0.74, 2.51], 4/8, p=0.34 | 1.83 [0.16, 3.59], 6/8, p=0.09 |
| loglog vs 2D IRT | 0.24 [-1.06, 1.35], 5/8, p=0.73 | 1.31 [0.72, 1.95], 8/8, p=0.008 |

The frozen test result therefore does not establish that 2D IRT beats ratio. Folds share models,
so these intervals are descriptive. Do not rank models by leave-one-out predictions: each model
then has a different reference set, which distorts every method built on the reference mean. (An
earlier draft of this section reported such rank correlations and concluded that ratio ranks
models worse than raw. That was an artifact; see the pairwise test below.)

The second 2D axis is confounded with decoder type. Ordered by theta2, all four autoregressive or
transducer models come first, then parakeet-ctc (5.0 dev, 6.2 test), then the three LibriSpeech-only
CTC models. Training data and CTC decoding cannot be separated with this model pool.

## Extra analyses on the saved responses (post hoc, 2026-11-29)

`python -m wercal.experiment --config <config> extras --regularization 0.3 --jobs 10
[--cap-insertions]` (plus `--allow-test` for test) writes `extras_reg0.3[_capins]/`. CPU only,
about 8 minutes per run. All of this was designed after the test results were seen, so it is
exploratory; none of it changes the frozen P4 numbers. The full-pool predictions reproduce the
frozen evaluation (within 0.01 pp on test, which was evaluated on the instance) and the family
ablations (within 0.02 pp). MAE in pp throughout; gains show [95% bootstrap over 8 models],
models improved, exact sign-flip p.

**Uncertainty (`comparisons.csv`).** On uncapped WER and uncapped MER, no 2D IRT gain over
refmean, ratio, loglog or 1D IRT survives a Holm correction over those four, on dev or test. On
capped test WER, 2D IRT beats loglog (Holm p=0.03) and refmean (0.047), but not ratio (0.16) or
1D IRT (0.16).

**MER (`main.csv`).** MER cannot exceed 100%, but pooled MER still counts repetition loops, in
both numerator and denominator. Test: ratio 4.97, loglog 4.32, 1D 4.13, 2D 3.57. 2D vs ratio: 1.40
[-0.14, 3.09], 5/8, p=0.17. Same ordering on dev (4.65, 4.24, 3.79, 3.06).

**Removing one reference model (`single_model_removal.csv`).** Over the 8 removals, the MAE of 2D
IRT changes by -0.06 to +0.36 pp on dev and -0.38 to +0.27 on test (removing whisper-base.en helps).
2D has lower MAE than ratio in all 8 variants on both splits, but the variants share most of their data.
Each variant averages the 7 held-out models other than the removed one.

**Reference pool size (`pool_size.csv`, every subset).** Test MAE by number of references:

| | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| refmean | 6.77 | 6.42 | 6.26 | 6.17 | 6.12 | 6.11 |
| ratio | 6.57 | 6.15 | 5.90 | 5.76 | 5.67 | 5.59 |
| 1D IRT | 6.70 | 5.94 | 5.55 | 5.30 | 5.11 | 4.97 |
| 2D IRT | 7.94 | 6.21 | 5.46 | 5.02 | 4.78 | 4.70 |

2D is the worst of these four with 2 references on both splits, and passes ratio at 4 on test (3 on
dev). loglog is unusable below about 5: it extrapolates to errors of thousands of pp and more.

**Source utterances needed (`source_size.csv`, 50 random draws).** Test MAE:

| Source utterances | 10 | 25 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|
| ratio | 8.84 | 7.46 | 6.61 | 6.24 | 5.89 | 5.59 |
| loglog | 6.09 | 5.67 | 5.35 | 5.20 | 5.10 | 4.94 |
| 1D IRT | 7.91 | 6.42 | 5.72 | 5.54 | 5.26 | 4.97 |
| 2D IRT | 9.26 | 6.83 | 5.79 | 5.43 | 5.05 | 4.70 |

refmean needs no source and scores 6.11, so on test ratio needs more than 100 utterances to beat it,
and both IRT models need about 50. Only the new model's source sample shrinks; references keep all 500.

**Several sources at once (`multi_source*.csv`).** Ability from all four other domains. Test MAE:

| | One source | All four | All, no paired AMI mic | All four, one source's budget |
|---|---|---|---|---|
| ratio | 5.59 | 3.73 | 3.91 | |
| loglog | 4.94 | 4.30 | 4.33 | |
| 1D IRT | 5.02 | 3.61 | 3.74 | 3.92 |
| 2D IRT | 4.80 | 3.32 | 3.49 | 3.81 |

Gain of all four over one source on test: ratio 1.86 [0.86, 3.21], 8/8, p=0.008; 2D 1.48 [0.75,
2.23], 8/8, p=0.008; 1D 1.41, p=0.02. On dev: ratio 1.72 (8/8, p=0.008), 1D 1.27 (p=0.02), 2D 0.85
(7/8, p=0.04). It mostly survives dropping the paired microphone (test ratio p=0.008, 2D p=0.06;
dev ratio p=0.055, 2D p=0.23) and, on the IRT rows, keeping the utterance budget fixed. loglog gains
less (test p=0.13). With capped WER, the gain without the paired microphone holds for 2D (test
p=0.016) but not for ratio (p=0.45). Between methods, 2D over ratio is 0.41 (p=0.58) on test.
Multi-source IRT fits items on all five domains; one-source rows here use that same fit.

**Ordering two models (`pairwise_order.csv`).** Two models are held out together and predicted from
the same 6 references. Share ordered correctly on test: raw 0.786, ratio 0.786 (identical by
construction), 1D 0.770, loglog 0.750, 2D 0.809. Dev: 0.821, 0.821, 0.821, 0.800, 0.857. No
uncertainty was computed for these.

**Where the error is (`breakdown.csv`).** On AMI SDM test, 1-2 word segments hold 6% of the words but
contribute 7.5 pp of insertion error to WER on average. IRT under-predicts that term by 1.8 pp. Both
IRT models share one insertion model, so 2D helps only with substitutions and deletions.

**Model assumptions (`assumptions.csv`).** Compared with 20 datasets simulated from the fit and refit:

- The Poisson insertion model is rejected. Dispersion is 57 on test (30 on dev) against a simulated
  maximum below 1, and it stays above the simulated range with the cap (1.25 on test, 1.06 on dev).
- 1D IRT leaves same-family models correlated (residual correlation 0.26 on test, 0.24 on dev;
  simulated -0.10). 2D removes most of this but not all (-0.23 vs -0.30 on test; -0.24 vs -0.30 on dev).
- 2D results do not depend on the optimizer seed: MAE 4.69 for four other seeds on test (3.76 to 3.81 on dev).

## Alternative insertion models (protocol, written before any of these were run)

Post hoc: the candidates were proposed after the test error breakdown was seen, so the test score
below is not an unbiased estimate, even though selection uses dev only.

Only the insertion part changes; substitutions and deletions keep the frozen 1D/2D IRT fit, and
regularization stays 0.3. Candidates (`src/wercal/irt/insertions.py`):

| Name | Insertion prediction for the held-out model |
|---|---|
| `poisson` | Frozen model |
| `poisson_dom` | Poisson, item effects shrunk to a fitted per-domain mean instead of to 0 |
| `nb` | Negative binomial with a fitted shared dispersion |
| `nb_dom` | Negative binomial, item effects shrunk to a per-domain mean |
| `cap_refmean` | Frozen Poisson on insertions capped at `n_ref`, plus the references' mean excess rate on the target |
| `cap_events` | As `cap_refmean`, with the excess scaled by (K+1)/(mean reference K+1), K = number of capped source utterances |
| `ratio_ins` | Ratio on the insertion rate alone |

- Target: uncapped test/dev WER, single source, 7 references, 160 predictions, as in P4.
- Selection: lowest dev MAE with the 2D sub+del part. Ties go to the earlier row.
- Dev check on selection bias: for each held-out model, choose by the other 7 models' MAE and score
  that choice on it (the fits still contain that model as a reference in other folds).
- Test: `loops` refuses to run unless a dev selection exists for the same code. It scores only
  the selected candidate and `poisson`, once, for 1D and 2D. If `poisson` is selected, test is not run.
- Report the gain with a model bootstrap and sign-flip p, whatever the result.

### Result: no candidate helps (2026-11-29)

Run with `loops --regularization 0.3` on dev, then once on test with `--selection`. MAE in pp:

| | poisson | poisson_dom | nb | nb_dom | cap_refmean | cap_events | ratio_ins |
|---|---|---|---|---|---|---|---|
| Dev, 2D | 3.769 | 3.673 | 4.646 | 4.205 | 3.851 | 3.786 | **3.671** |
| Dev, 1D | 4.316 | 4.327 | 5.168 | 4.862 | 4.304 | 4.242 | 4.328 |
| Test, 2D | 4.698 | | | | | | 4.675 |
| Test, 1D | 4.972 | | | | | | 5.003 |

- `ratio_ins` was selected, with a dev gain of 0.10 [-0.23, 0.48], 4/8 models, p=0.62. Its margin over
  `poisson_dom` is 0.002 pp. The nested check is negative: choosing a candidate without the held-out
  model is 0.12 pp worse than always using Poisson.
- Test gain of the selected model: 2D 0.02 [-0.41, 0.43], 4/8, p=0.94; 1D -0.03, p=0.90. The frozen
  Poisson model stays as the reported method. No other candidate was scored on test.
- `ratio_ins` is not a loop model: it applies the ratio method to insertions. It nearly removes the
  average insertion bias on SDM (test -3.12 to +0.63 pp) but increases the absolute insertion error
  there (9.22 to 10.28 pp).
- The negative binomial fits reached the same optimum from five random starts on both folds checked, so
  their result is not an optimization failure.
- Ceiling: with the true target insertions substituted, 2D MAE would be 2.70 on dev and 2.91 on test (1D
  4.02 and 4.53). Insertions do limit 2D; none of these candidates predicts them better.
- Why: on SDM, three utterances hold about half of all insertions for whisper-base.en (48% dev, 52% test)
  and whisper-small.en (54%, 38%), and for whisper-large-v3-turbo on test (58%, against 10% on dev). Its
  insertions above `n_ref` were 1.4 pp of WER on dev and 14.6 pp on test. Every non-Whisper model has 1 to 3 pp.
  Such rare events, specific to one model family, are hard to predict from another domain. Preventing
  loops while decoding is the more direct fix, and needs a GPU rerun.

## Guarded Whisper decoding (protocol, written before any guarded run)

Post hoc, for the same reason as above: loops were found by inspecting dev and test insertions. The
frozen greedy results stay the main numbers; this is a labelled addition, reported either way.

Only the three Whisper models are decoded again. The other five models, the manifests, the normalizer
and the frozen regularization (0.3) do not change. Decoding stays one utterance at a time, as in the
frozen runs; each utterance is decoded with its own seed (config seed plus a hash of its id), so results
do not depend on order or on a restart.

| Guard | Decoding |
|---|---|
| `greedy` | Frozen runs: temperature 0, no thresholds |
| `loopguard` | Temperatures 0, 0.2, ..., 1.0; move on while the compression ratio is above 1.35 |
| `fallback` | Whisper's documented defaults: as `loopguard`, plus mean log probability below -1.0, plus skipping a segment as silence when that and no-speech probability above 0.6 both hold |

1.35 is the threshold Transformers documents; it is applied to token ids, so it differs from the 2.4
OpenAI applies to text.

- Check first, on the instance: greedy decoding of one dev task must reproduce the saved hypotheses.
- Selection on dev only: the guard (greedy included) with the lowest WER averaged over the 3 Whisper
  models and 5 dev domains (15 equal cells). WER, not calibration error, so calibration is not tuned.
  Ties go to the earlier row. If greedy is lowest, test is not run.
- Test: scored once with the selected guard. The code refuses a guard that dev did not select, and refuses
  test if guarded test hypotheses exist for another guard.
- Report per-cell WER, loop counts (insertions above `2 * n_ref + 5`), and the P4 table with guarded Whisper
  in the pool. Guarded Whisper changes both the references and the targets, so the MAE change mixes better
  prediction with an easier target. Also report the MAE on the five non-Whisper held-out models alone,
  whose targets do not change.

### Result: guarded decoding helps Whisper's WER, not clearly the calibration method (2026-11-29)

Run on g4dn.2xlarge, 21:06 to 23:06 UTC (about 2 h; about $1.50 at the $0.752/h list price). Greedy decoding of
AMI SDM dev reproduced 500/500 saved hypotheses for whisper-base.en and whisper-large-v3-turbo (small.en and
the other cells were not checked). Test was decoded and scored once, with the guard dev selected.

Whisper cells, mean WER (%) over 3 models x 5 domains:

| | Dev WER | Dev ins | Dev del | Test WER | Test ins | Test del |
|---|---|---|---|---|---|---|
| greedy (frozen) | 16.35 | 5.59 | 4.91 | 19.37 | 7.81 | 4.98 |
| loopguard | 13.79 | 3.03 | 4.92 | not run | | |
| fallback (selected on dev) | **13.49** | 2.72 | 5.15 | **14.55** | 3.00 | 5.19 |

- AMI SDM test WER: whisper-base.en 74.5 to 44.0, small.en 58.0 to 39.4, turbo 47.1 to 34.8. Elsewhere it changes by at
  most about 10 pp, and only 154 of 7500 hypotheses change on test. Fallback is not free: empty outputs on SDM
  test go from 14 to 54 for base.en and from 1 to 41 for small.en (deletions 14.3 to 15.6 and 12.9 to 14.4),
  and base.en AMI IHM gets worse (20.2 to 22.0).
- MAE (pp), 160 predictions, regularization 0.3:

| Method | Dev frozen | Dev guarded | Test frozen | Test guarded |
|---|---|---|---|---|
| raw | 21.85 | 19.83 | 24.92 | 21.67 |
| ratio | 5.10 | 4.85 | 5.59 | 5.04 |
| 1D IRT | 4.32 | 4.03 | 4.97 | 4.54 |
| 2D IRT | 3.77 | 2.87 | 4.70 | **3.23** |

- Those changes mix easier targets with better prediction. For the five non-Whisper held-out models, whose targets do
  not change, the MAE change is small: test ratio 5.19 to 4.80, 1D 4.85 to 5.27, 2D 3.91 to 3.79, gain 0.12
  [-0.38, 0.46], p=0.63. On dev 2D changes 3.58 to 3.36 (p=0.25). The improvement over all models is mostly
  in the held-out Whisper models, whose own targets got easier: test 2D 6.01 to 2.29.
- Over all 8 models on test, the 2D change from frozen to guarded is 1.47 pp, 7/8 models (p=0.08, 95% CI [0.20, 3.05]
  over models), but it includes the easier targets above. On guarded data, 2D over ratio is 1.82 pp [0.20, 3.55]
  (p=0.09, 6/8); 2D over 1D is 1.32 [0.10, 2.50] (p=0.09, 5/8). Those intervals exclude zero and the exact p-values
  do not reach 0.05, with 8 models. Compare 0.89 and 0.27 (frozen).
- Interpretation: the order of the methods is unchanged (2D, 1D, ratio, raw). With loops removed the gap from 2D to
  ratio and 1D is wider (not to raw), but neither exact p-value on test reaches 0.05. On the five
  non-Whisper held-out models the 2D gap to ratio shrinks (1.28 to 1.01), so the wider overall gap to ratio comes from
  the Whisper targets that changed. The frozen table stays the main result. A guard is a decoding choice; the calibration methods are unchanged.
- Loops over the 15 Whisper cells: test 43 to 17, dev 19 to 6 (loopguard 9). Empty outputs: test 28 to 125, dev 14 to
  110 (loopguard 14). Dev chose fallback over loopguard by 0.30 pp of WER, with no uncertainty computed, and that
  choice costs 96 more empty outputs on dev.
- Partial check, not an independent reimplementation: 32 of the 160 guarded 2D predictions were recomputed by calling
  the same model class directly, within 0.000015 of the saved values (as a fraction of WER). It tests only the
  evaluation loop. Ratio, 1D, the MAE averages, the intervals and the WER table were not recomputed. Guarded family
  ablations, `analyze` and the capped check were not run. Only guarded decoding is sealed on test, not
  `evaluate --guard`. Seeded decoding was repeated on six dev loops of whisper-base.en only. The frozen inputs were not
  changed, and dev and test files were copied off and matched by hash.

## Discrimination-only IRT (protocol, written before any fit)

Post hoc. The report argues that IRT may help because some utterances give more evidence about ability.
1D IRT fixes every utterance's discrimination at 1, so only 2D IRT tests this, together with a second ability.

Model `irt1d_a`: correctness is Binomial(n_i, sigmoid(a_i * theta_m - b_i)), one ability per model, with a ridge
(strength 0.3, the frozen value) on theta, b and a_i - 1. This is frozen 2D IRT without the second axis. `a_i` is not
constrained to be positive. Insertions, data, folds and regularization are unchanged, and there is one candidate and
no tuning. The start is random, as in 2D IRT.

- Validity gate: `irt1d` and `irt2d` recomputed in the same run must match the saved frozen dev MAE within 0.02 pp.
- Primary: dev MAE (160 predictions) of `irt1d_a` against `irt1d`.
- Test rule: test is scored, once, only if dev MAE of `irt1d_a` is lower than that of `irt1d`. Otherwise stop. The test
  data have been seen many times, so a test score is post hoc however it turns out.
- Secondary: `irt1d_a` against `irt2d` (does a second ability add anything beyond discrimination?) and `ratio`. Gains
  carry a bootstrap over the 8 models and an exact sign-flip p-value, with Holm over the three comparisons.
- Dev diagnostics, never used to select: the distribution of a_i, the share of negative a_i, four other seeds, loading
  ridge 0.1 and 1.0, and the correlation of a_i with utterance length.
- Not planned: guarded or capped responses, family ablations, and pool sizes.

### Result: no clear gain from discrimination alone (2026-11-29)

Run with `discrimination --regularization 0.3`. The validity gate passed: recomputed 1D and 2D equal the saved dev
results. Dev improved on 1D (4.134 against 4.316), so the rule allowed one test scoring. MAE in pp, 160 predictions:

| | ratio | irt1d | irt1d_a | irt2d |
|---|---|---|---|---|
| Dev | 5.098 | 4.316 | 4.134 | 3.769 |
| Test | 5.591 | 4.972 | 4.785 | 4.698 |

Gain of `irt1d_a`, with 95% bootstrap over the 8 models, models improved, exact sign-flip p (all Holm p at least 0.72):

| Against | Dev | Test |
|---|---|---|
| irt1d | 0.18 [-0.62, 0.97], 4/8, p=0.68 | 0.19 [-0.86, 1.19], 4/8, p=0.73 |
| irt2d | -0.37 [-0.98, 0.28], 2/8, p=0.33 | -0.09 [-0.90, 0.82], 3/8, p=0.86 |
| ratio | 0.96 [-0.36, 2.31], 5/8, p=0.24 | 0.81 [-0.51, 2.04], 5/8, p=0.27 |

- A dev gain this uncertain passed the rule because the rule only asked for a lower mean. A stricter rule would not
  have scored test. Test data had been seen many times, so the test row is post hoc.
- The effect depends on the kind of model, in the same direction on both splits: it helps all three LibriSpeech-only
  CTC models (test: hubert 7.22 to 5.45, wav2vec2-base 6.66 to 4.18, wav2vec2-large 6.28 to 5.38) and hurts both
  Parakeets (ctc 1.13 to 2.62, tdt 2.93 to 5.18). Whisper changes little on average (5.18 to 5.16). The pool is too
  small to separate model type from chance.
- Whether the second ability adds anything beyond discrimination is not established: 2D is ahead by 0.37 on dev and
  0.09 on test, and neither interval excludes zero.
- The fitted discriminations vary (test mean 0.66, sd 0.70, 7.4% negative). 16 to 18% of their variance lies between the
  two domains of a fold, and AMI SDM has the lowest mean (0.22 on test, against 1.03 on LibriSpeech test-clean). They are
  nearly unrelated to utterance length (rank correlation 0.08). The scale of a_i is not separately identified, so read
  these numbers as descriptive.
- Diagnostics on dev: four other seeds give the same MAE to three decimals; loading ridge 0.1 gives 4.177 and 1.0 gives
  4.101. Neither was used to select.
- Checks: 20 of the 160 dev and 20 of the 160 test `irt1d_a` predictions were recomputed with separate code (alternating
  Newton steps, not the project's optimizer or model class), within 0.007 pp. Only the response table was loaded through
  the project. Frozen 1D, 2D and ratio predictions match the saved ones within 0.0062 pp. Not checked separately: the
  bootstrap intervals and p-values.
- Not run: guarded or capped responses, family ablations and pool sizes.

## Cross-corpus comparison with the report's choices (protocol, written before any fit)

Post hoc. The team report of 2026-11-29 (5 recognizers, 256 test utterances) and this repository answer slightly different
questions. This run keeps our 8 recognizers and 500 utterances and adopts the report's choices where they fit the question
better: cross-corpus pairs only, the target anchor mean as a main method, a condition offset in IRT, and resampling by
speaker, talk and meeting series. No new audio is decoded. Before this protocol, saved responses were run on the report's
pairs with the frozen models (raw, target mean, ratio, 1D, 2D; dev and test; greedy and loop-guarded), so those numbers
are already known. No model with a condition offset has been fitted.

Pairs: ordered pairs of domains from different corpora (LibriSpeech, TED-LIUM, AMI). AMI IHM and SDM are one corpus.
16 pairs x 8 models = 128 predictions. Secondary: the report's 10 pairs (no SDM), 80 predictions.

Methods:
- `raw`, `refmean` (target anchor mean), `ratio`: no fitting. `irt1d`, `irt2d`: frozen models, ridge 0.3.
- `irt1d_c`: logit P(correct) = theta_m + c_d - b_i. One unpenalized offset c_d per domain; ridge on theta and b.
- `irt2d_c`: frozen 2D IRT plus c_d. Isolates the offset.
- `irt2d_r`: logit = theta_m1 + l_i theta_m2 + c_d - b_i, the form of the report's Eq. (4). Ridge on theta, b, l.
Insertions and eta use the frozen Poisson model at ridge 0.3 for every IRT method, so only the correctness model differs.
The report's insertion model, penalties for the other parameters and optimizer are not published, so `irt2d_r` is not a
reproduction of the report's model.

Selection on dev: for each new model, the ridge in {0.03, 0.1, 0.3, 1, 3, 8} with the lowest dev MAE over the 128
predictions (tie: larger ridge). A choice on the edge of the grid is reported and not extended. Frozen models are not
retuned; dev MAE of the frozen models on the same grid is reported as a diagnostic only.

Test rule: every method above is scored on test exactly once with its dev ridge, whatever dev shows, and all are reported.
There is no selection between methods, so there is no dev threshold. The code hash and ridges are fixed by dev
selection.json. Gate, dev and test: recomputed `irt1d`, `irt2d` and `ratio` must match the saved frozen predictions within
0.02 pp, every prediction.

Comparisons, 128 predictions, greedy responses: bootstrap over 8 recognizers and exact sign-flip p.
- Family A (Holm over 3): ratio vs refmean; irt2d vs refmean; irt2d vs ratio.
- Family B (Holm over 3): irt1d_c vs irt1d; irt2d_c vs irt2d; irt2d_r vs irt2d.
- raw vs ratio on its own. With 8 recognizers the smallest possible p is 0.0078, so 0.023 after Holm over 3.
A gain is called clear only if Holm p < 0.05 and the dev gain has the same sign.

Grouped resampling, test only: resample LibriSpeech speakers (within each split), TED talks, and AMI meeting series
(IHM and SDM together), then recompute actual and predicted WER. 2,000 draws for raw, refmean, ratio. 200 draws with full
refits for irt1d, irt2d and irt2d_r. Intervals are 95% percentile, (a) with recognizers fixed, and (b) resampling
recognizers within each draw as well (anchors are not resampled). AMI test has only 4 series, so (a) and (b) are crude.

Sensitivity, after test and with the same ridges, reported in full: loop-guarded (`fallback`) responses; the report's 10
pairs; AMI IHM, AMI SDM and other targets; and a report-like pool (base.en for tiny.en, small.en, wav2vec2 base and large,
Parakeet CTC; four conditions; 10 pairs). No claim is based on a sensitivity run alone.

Not run: the report's white-noise test (needs new decoding), leave-one-meeting-series-out refits, family ablations.

### Result: calibration holds, no clear winner among calibrated methods, offset gives no clear gain (2026-11-30)

The gate passed (dev gap 0.0 pp, test 0.0062 pp). Dev ridges: irt1d_c 1, irt2d_c 1, irt2d_r 0.3, none on the edge of the
grid. Test was scored once. The first launch stopped on an argument check before loading data; only the stage dispatch
in `experiment.py` was changed. MAE in pp, 128 cross-corpus predictions, 8 recognizers:

| | raw | refmean | ratio | irt1d | irt1d_c | irt2d | irt2d_c | irt2d_r |
|---|---|---|---|---|---|---|---|---|
| Dev | 24.02 | 5.90 | 5.31 | 4.77 | 4.61 | 3.92 | 3.88 | 4.31 |
| Test | 27.00 | 5.90 | 5.58 | 5.26 | 4.95 | 4.68 | 5.01 | 4.84 |
| Test, report's 10 pairs | 13.20 | 4.58 | 4.01 | 4.10 | 4.04 | 3.39 | 3.83 | 3.81 |
| Test, AMI IHM targets | 19.82 | 10.13 | 8.39 | 7.93 | 8.03 | 7.25 | 9.03 | 8.36 |
| Test, AMI SDM targets | 50.00 | 14.07 | 14.98 | 11.68 | 10.72 | 12.01 | 12.54 | 12.08 |
| Test, other targets | 22.25 | 2.18 | 1.92 | 2.54 | 2.30 | 1.71 | 1.54 | 1.62 |

| Test comparison | Gain [95% over recognizers], models, p, Holm p | Grouped resampling, recognizers fixed | Both resampled |
|---|---|---|---|
| ratio vs raw | 21.42 [16.79, 25.58], 8/8, 0.008, 0.008 | [14.97, 26.02] (2,000) | [12.82, 27.49] |
| ratio vs refmean | 0.32 [-2.58, 3.36], 4/8, 0.85, 0.98 | [-1.05, 1.09] (2,000) | [-3.10, 3.22] |
| irt2d vs refmean | 1.22 [-0.90, 3.37], 5/8, 0.33, 0.98 | [-0.09, 1.91] (200) | [-1.34, 3.21] |
| irt2d vs ratio | 0.90 [-0.65, 2.55], 4/8, 0.36, 0.98 | [0.21, 1.53] (200) | [-1.19, 2.65] |
| irt1d_c vs irt1d | 0.31 [-0.20, 0.79], 5/8, 0.29, 0.87 | not run | not run |
| irt2d_c vs irt2d | -0.33 [-0.87, 0.16], 3/8, 0.30, 0.87 | not run | not run |
| irt2d_r vs irt2d | -0.16 [-0.85, 0.49], 3/8, 0.65, 0.87 | [-0.62, 0.36] (200) | [-0.85, 0.78] |

- Only ratio vs raw is clear. With recognizers fixed, 2D beats ratio under speaker, talk and meeting resampling; once
  recognizers are resampled too, it does not. That is a statement about these 8 recognizers, not about new ones.
- The offset removes most ridge sensitivity in 1D (dev MAE at ridge 8: 12.01 without, 4.62 with), but gives no clear gain.
- **Several optima.** Diagnostic, 8 starts, not used to select. Frozen `irt2d` is stable (test MAE 4.67 to 4.68; at most
  one prediction moves by more than 0.5 pp). The offset forms are not: `irt2d_c` 4.85 to 5.55 and `irt2d_r` 4.49 to 4.84,
  with single predictions moving by up to 35 and 37 pp. The scored seed 0 is not at the lowest objective for 38 and 2 of
  128 predictions; at the lowest of 8 objectives MAE is 5.00 and 4.76. On dev, 3.88 to 4.44 and 3.93 to 4.63, so the
  ridge choice partly follows start noise. On the report-like pool (greedy) `irt2d_r` ranges 3.92 to 5.85 and frozen
  `irt2d` 4.90 to 4.96. The report's own optimizer is unknown, so this shows a risk, not a fault.
- Sensitivity, loop-guarded: refmean 5.95, ratio 5.60, irt1d 5.22, irt2d 3.51, irt2d_c 3.71, irt2d_r 3.91. irt2d vs
  refmean 2.43, 6/8, p=0.031, Holm 0.094; vs ratio 2.08, p=0.10. Report-like pool, refmean / ratio / irt2d / irt2d_r:
  greedy 4.48 / 5.00 / 4.96 / 4.86; guarded 4.99 / 5.13 / 4.03 / 4.09. The rank of refmean and 2D depends on loops.
- Checks: raw, refmean, ratio and all actual values recomputed exactly from the response table; every gain, p and Holm p
  in the table recomputed. IRT refits with separate code (own objective, starts and settings): irt1d_c 24 predictions
  within 0.0006 pp. Against seed 0, 5 of 24 irt2d_c and 2 of 24 irt2d_r differ by more than 0.05 pp (up to 5.7 and 9.5),
  because of the optima above; best of 8 against best of 8, all 48 agree within 0.0032 pp. Grouped intervals of the
  simple methods were recomputed with separate code and another random stream. Not checked separately: the 200 refit draws.
- AMI test has 4 meeting series, so grouped intervals are crude. The irt2d_r draws use one start and include start noise.
- TED groups follow the id prefix: 11 named talks plus two anonymous speaker labels (S182, S164; 13 of 500 test utterances),
  which are resampled as their own groups because the ids do not say which talk they come from.

Own family removed (new summary of saved ablation predictions, chosen on 2026-11-30 after seeing the team slides, post
hoc): each held-out recognizer predicted without anchors of its own family, 128 cross-corpus predictions.

| | raw | refmean | ratio | irt1d | irt2d |
|---|---|---|---|---|---|
| Dev | 24.02 | 6.53 | 6.33 | 5.39 | 5.16 |
| Test | 27.00 | 6.49 | 6.53 | 5.88 | 5.48 |

Ratio vs raw improves 8/8 (p=0.008) on both. 2D vs refmean: test 1.00, 4/8, p=0.41. HuBERT has no family mate, so its rows
do not change; wav2vec2 and HuBERT are separate families here although both are self-supervised.

AMI targets, 2D against 1D (new summary of saved predictions, post hoc). Only 2D uses which utterances failed: the 1D
ability depends only on the held-out source totals, so moving the same errors between utterances leaves its prediction
unchanged (checked on dev, and in `tests/test_handoff.py`). Dev 7.77 vs 8.81 (5/8, p=0.42), test 9.63 vs 9.80 (4/8,
p=0.91), test with loops suppressed 6.79 vs 9.63 (6/8, p=0.09). All p-values are uncorrected.

## Reporting limits

- Folds share models and domains, so they are not independent. Report MAE with per-fold
  results, not significance tests.
- Ability-to-proxy correlations use 8 models. They are descriptive, and 2D axes can rotate or
  flip sign.
- Hub datasets are not revision-pinned. Keep the manifests and the staged audio from each run.
