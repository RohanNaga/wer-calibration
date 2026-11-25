# Report additions supported by the current evidence

This draft reflects implementation and validation completed before the first real pilot
could be submitted. The Delta logs show successful environment setup, a successful synthetic
smoke run, successful planning/dry-run validation, and completed checkpoint downloads. The
Slurm maintenance response occurred before any job IDs were recorded. No real-corpus ASR
WER or cross-corpus prediction errors have been measured in this run.

## Replacement for Methodology: Current progress and next step

We have implemented the experiment pipeline, including seeded utterance manifests, shared
text normalization, per-utterance word-error counts, frozen-model inference adapters,
and leave-one-model-out cross-dataset evaluation. The calibration implementations include
the raw-source-WER baseline, reference-ratio normalization, a one-dimensional count-based
IRT model, and an exploratory two-dimensional extension. Inference supports Whisper and
wav2vec 2.0 through Transformers and Parakeet through NeMo. Raw hypotheses and scored
responses are cached separately, with manifest hashes and resolved model revisions recorded
to make runs traceable and resumable.

We configured the first development pilot to use Whisper base.en, wav2vec2 base 960h, and
Parakeet TDT 0.6B v2 on 100 utterances each from LibriSpeech dev-clean and TED-LIUM development
data. These are configured sample sizes, not yet completed real-data measurements. The
six model/domain tasks feed a common evaluation harness. The next step is to complete
this audio-to-prediction pilot before scaling the reference pool or interpreting latent
dimensions.

## Additional methodology: count likelihood and WER reconstruction

For model m and utterance i, let N_i be the normalized reference word count and let
K_mi = N_i - S_mi - D_mi be the number of correctly aligned reference words. Our initial
correctness model is

\[
K_{mi} \sim \operatorname{Binomial}(N_i,p_{mi}),\qquad
p_{mi}=\sigma(\theta_m-b_i).
\]

We model insertions separately, with reference length as exposure:

\[
I_{mi} \sim \operatorname{Poisson}(N_i\lambda_{mi}),\qquad
\log\lambda_{mi}=\gamma_i-\eta_m.
\]

The expected target WER is reconstructed as

\[
\widehat W_{m,t}=
\frac{\sum_{i\in t}N_i\left(1-\widehat p_{mi}+\widehat\lambda_{mi}\right)}
     {\sum_{i\in t}N_i}.
\]

This separates missed/substituted reference words from insertions and allows predicted WER
to exceed 100%. Correctness ability theta and insertion propensity eta are estimated
separately; "one-dimensional IRT" refers to the correctness component. We use L2 penalties
and L-BFGS optimization. The binomial and Poisson likelihoods are working approximations:
within-utterance error dependence and insertion overdispersion remain empirical questions.

For each held-out model, item parameters are fitted using reference-model responses on the
source and target domains. Those item parameters are then fixed while the held-out model's
ability and insertion propensity are estimated from its source responses only. The held-out
target error counts are used only to measure prediction error. Reference-model target
responses are an input to the proposed calibration setting: this is anchor-based transfer,
not prediction on a completely unobserved target corpus.

The exploratory 2D correctness model replaces theta_m - b_i with a_i^T theta_m - b_i.
Its item loadings are regularized around a first-axis loading of one and a second-axis
loading of zero. Dimensions are not intrinsically identifiable or automatically associated
with acoustic properties. We will not label an axis as noise robustness without additional
evidence. The initial pilot compares raw WER, ratio normalization and 1D IRT; 2D remains
an exploratory implementation pending development-data evidence.

## Analytical motivation for the ratio baseline

Suppose WER factorizes as W_m,d = a_m b_d, where a_m captures a model's error scale and b_d
captures domain difficulty. For a held-out model m and a fixed reference set R excluding m,

\[
\widehat W_{m,t}^{\mathrm{ratio}}
=\frac{W_{m,s}}{\overline W_{R,s}}\overline W_{R,t}
=\frac{a_m b_s}{\overline a_R b_s}\overline a_R b_t
=a_m b_t=W_{m,t},
\]

provided the reference source average is positive. Thus the ratio predictor is exact under
a common multiplicative domain effect. It is not expected to be exact when models have
different domain sensitivities, such as rank reversals. This provides an explicit assumption
to test, rather than assuming normalization must improve prediction.

## Replacement for Experiments: Current results and next step

We have completed implementation checks, but not the real-data ASR comparison. A synthetic
test with three artificial systems and two artificial domains successfully exercised the
shared scorer, all four calibration implementations, and report generation on Delta. The
fixture has four artificial utterances per domain and constructs target error rates to be
twice source error rates for every system. Ratio normalization achieved zero prediction
MAE in this fixture, while directly transferring source WER gave 20.0 percentage points
MAE, as expected from the fixture's multiplicative construction. These values are software
sanity checks, not ASR benchmark results or evidence of superiority over IRT.

The same fixture produced MAEs of approximately 9.94 and 11.46 percentage points for 1D
and 2D IRT respectively. These fitted values are not expected to be zero: the fixture was
constructed for multiplicative WER scaling, not generated from either fitted IRT likelihood.
We do not use this example to rank the methods or select hyperparameters. In a short report,
the zero-error ratio check can be described in prose without adding a synthetic results table.

Separately, 28 automated offline checks passed on the local development machine. Relevant
checks cover aggregate error counting, incomplete or duplicate responses, interrupted-run
recovery, and invariance of a held-out prediction to changes in that model's target error
counts. Those tests support the software implementation; they do not establish predictive
accuracy on real speech or validate the likelihood assumptions. The full 28-test suite has
not been shown to run on Delta; the Delta output confirms the synthetic smoke run only.

Environment setup and checkpoint downloads completed on Delta. The first Slurm submission
was blocked by scheduled scheduler maintenance before any jobs were assigned IDs. Therefore,
the configured real-data pilot has not yet produced transcripts, response matrices or measured
WERs. Once scheduling resumes, we will run the pilot, inspect its WER matrix, and compare
cross-domain prediction MAE before scaling to additional conditions, models and AMI.

## Evaluation details to fix before viewing real results

- The pilot uses development partitions only; final-test settings will be fixed after
  development analysis. Treat each corpus/split as a separate domain.
- Every ASR model receives the same manifest-selected utterances within a domain.
- WER uses total S+D+I divided by total reference words, not mean utterance WER.
- Each evaluated model is excluded from the reference group on both domains.
- Three models and two domains produce six held-out ordered-pair predictions per method.
- Report mean absolute prediction error in percentage points over these six predictions,
  and retain individual-fold results. Six correlated folds are a pilot, not six independent
  replications of generalization.
- Choose regularization and any decision to use 2D on development data. There are only two
  reference models per pilot fold, so latent estimates may depend strongly on regularization.
- Reference-family ablations are implemented, but no measured robustness result is available.
  Groups with fewer than two remaining references are reported as skipped.

## Useful additional work while the scheduler is unavailable

On the local development machine, additional synthetic experiments can test specific
scientific failure modes: increasing model-specific domain interactions, adding insertion
errors, changing utterance lengths, and varying reference-pool size. A dedicated IRT
simulation could generate counts from known binomial/Poisson parameters and evaluate
held-out predictive recovery. Predictive recovery is a clearer target than direct 2D axis
recovery because latent axes can rotate or reflect. These experiments have not yet been run
and must remain proposed work until their inputs, seeds and outputs are recorded.

The maintenance notice should occupy one factual sentence in a progress report. It explains
why the real pilot is pending; it does not replace evidence for the project's central claim.
Do not describe real-corpus WER, cross-dataset calibration gains, interpretable dimensions,
or an end-to-end audio inference run as completed at this stage.
