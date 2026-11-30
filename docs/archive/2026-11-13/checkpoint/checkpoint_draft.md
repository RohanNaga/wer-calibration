# Checkpoint draft

Paste-ready replacement body. Keep the existing title, authors, abstract and TA discussion.
The corresponding LaTeX and bibliography are checkpoint_sections.tex and checkpoint_refs.bib.

## Introduction

Word error rate (WER) summarizes the substitutions, deletions, and insertions made
by an automatic speech recognition (ASR) system. However, a score depends on both
the recognizer and the speech being evaluated. Comparing scores from different
corpora can therefore confound model performance with dataset difficulty.
Cross-dataset evaluation is important in ASR; for example, the Whisper study
examines generalization without dataset-specific fine-tuning [Radford et al., 2023](https://proceedings.mlr.press/v202/radford23a.html).
Previous work has also studied alternatives to WER, including match error rate
and word information lost [Morris et al., 2004](https://www.isca-archive.org/interspeech_2004/morris04_interspeech.html). Our project retains WER as the
quantity to predict and investigates whether shared reference systems can adjust
for differences between evaluation datasets.

Item response theory (IRT) provides a way to jointly describe respondent ability
and item difficulty. Lalor et al. [Lalor et al., 2016](https://aclanthology.org/D16-1062/) applied IRT to NLP evaluation,
accounting for differences in evaluation-item characteristics. More directly,
Oliveira and Prudêncio [Oliveira and Prudencio, 2026](https://www.sciencedirect.com/science/article/pii/S0885230825000427) used IRT to estimate speech
difficulty and analyze ASR performance on synthesized speech with additional
noise conditions. Building on this line of work, we focus on a specific
cross-dataset prediction task: can an evaluated model's source-domain responses,
together with reference-model responses on both domains, predict its target WER?
We compare direct transfer of source WER, reference-ratio normalization, and
count-based IRT on natural speech corpora. The evaluation excludes each tested
model from its reference pool and measures prediction error on its hidden target
outcomes. We will also examine sensitivity to the choice of reference models.

## Data and Experimental Setup

We will use LibriSpeech [Panayotov et al., 2015](https://www.clsp.jhu.edu/wp-content/uploads/2015/11/icassp2015_librispeech.pdf), TED-LIUM 2 [Rousseau et al., 2014](https://aclanthology.org/L14-1079/),
and AMI [Carletta et al., 2006](https://www.research.ed.ac.uk/en/publications/the-ami-meeting-corpus-a-pre-announcement/) to cover read speech, talks, and meetings.
Development partitions will be used to select calibration settings; final
evaluation will use the corresponding test partitions after those settings are
fixed. LibriSpeech clean and other splits will be treated as separate domains.
The initial pilot is configured for 100 utterances from LibriSpeech
`dev-clean` and 100 from TED-LIUM development data, using seed 0.

The pilot uses the fixed checkpoints `openai/whisper-base.en` [Radford et al., 2023](https://proceedings.mlr.press/v202/radford23a.html),
`facebook/wav2vec2-base-960h` [Baevski et al., 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/92d1e1eb1cd6f9fba3227870bb6d7f07-Paper.pdf), and
`nvidia/parakeet-tdt-0.6b-v2` [NVIDIA, 2025](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2).
The ASR models will not be fine-tuned. Requested checkpoint revisions are resolved
to immutable commits and recorded for inference. These configured sample sizes
and model choices do not represent completed real-data experiments.

The implemented preparation pipeline filters references, sorts eligible utterance
IDs, and draws one seeded manifest per domain. Every model receives the same
manifest. We exclude TED-LIUM segments marked
`ignore_time_segment_in_scoring` and references that become empty after
normalization. Both references and hypotheses pass through the same Whisper
English text normalizer, which standardizes case, punctuation, numbers, and
fillers. Other nonempty utterances are retained without a minimum-length or
speaker-balancing rule. Selected audio is cached as mono 16 kHz WAV; raw
hypotheses and per-utterance error counts are stored separately.

The corpus sources are the Hugging Face repositories
`openslr/librispeech_asr`, `distil-whisper/tedlium-dev-test`, and
`edinburghcstr/ami`. We will preserve manifests and cached audio for exact
reruns, since the current loader does not pin dataset revisions. When adding AMI,
we will use the upstream individual-headset speech segments and transcripts as
provided, without filtering overlap or performing new diarization. We will record
selected utterance counts, reference-word totals, and audio duration when
preparation completes.

## Methods

### Error-count representation
For model $m$ and utterance $i$, let $S_{mi}$, $D_{mi}$, and $I_{mi}$ denote
substitutions, deletions, and insertions, and let $N_i$ be the number of normalized
reference words. Corpus WER is
$$
W_{m,d}=\frac{\sum_{i\in d}(S_{mi}+D_{mi}+I_{mi})}{\sum_{i\in d}N_i}.

$$
We retain counts rather than averaging utterance WERs, so each reference word has
equal weight in the aggregate. Missing hypotheses cause an error rather than
removing difficult examples; an explicitly empty hypothesis is scored as deleting
all reference words.

### Raw and reference-ratio baselines
Let $s$ and $t$ be source and target domains, and let $R$ be the reference models,
excluding the evaluated model $m$. The raw baseline predicts
$\widehat W^{\mathrm{raw}}_{m,t}=W_{m,s}$. Let
$\overline W_{R,d}=|R|^{-1}\sum_{r\in R}W_{r,d}$.
The ratio predictor is
$$
\widehat W^{\mathrm{ratio}}_{m,t}
=\frac{W_{m,s}}{\overline W_{R,s}}\overline W_{R,t}.

$$
The source reference average must be positive. If $W_{m,d}=a_m b_d$ for a common
multiplicative domain effect $b_d$, the reference averages share the same factor,
and the ratio equation exactly recovers $a_m b_t$. This states the assumption
under which the baseline succeeds; model-specific domain effects may violate it.

### Count-based IRT
We model correctly aligned reference words as $K_{mi}=N_i-S_{mi}-D_{mi}$:
$$
K_{mi}\sim\operatorname{Binomial}(N_i,p_{mi}),\qquad
p_{mi}=\sigma(\theta_m-b_i),

$$
where $\sigma$ is the logistic function, $\theta_m$ is model ability, and $b_i$ is
utterance difficulty. Insertions have a separate count model:
$$
I_{mi}\sim\operatorname{Poisson}(N_i\lambda_{mi}),\qquad
\log\lambda_{mi}=\gamma_i-\eta_m.

$$
Here $\gamma_i$ represents an item insertion-rate effect and larger $\eta_m$
represents lower insertion propensity. One-dimensional IRT refers to the
correctness component; insertion propensity is estimated separately. We use
L2-regularized likelihood fitting with L-BFGS optimization. The initial
regularization coefficient is 1.0 and any changes will be chosen on development
data. The binomial and Poisson likelihoods are approximations whose adequacy
remains to be evaluated.

For each held-out model, reference responses on source and target items are used
to estimate item parameters. We then hold item parameters fixed and estimate
$\theta_m$ and $\eta_m$ using only that model's source responses. Target WER is
predicted by
$$
\widehat W^{\mathrm{IRT}}_{m,t}
=\frac{\sum_{i\in t}N_i(1-\widehat p_{mi}+\widehat\lambda_{mi})}
       {\sum_{i\in t}N_i}.

$$
This includes all error types and allows WER above 100%. Reference-model target
responses are an explicit input; the evaluated model's target error counts are
reserved for assessment. An exploratory two-dimensional implementation replaces
$\theta_m-b_i$ with $\boldsymbol a_i^{\mathsf T}\boldsymbol\theta_m-b_i$.
We will consider it after the initial pilot, without assuming that its additional
complexity improves prediction or that its axes have an acoustic interpretation.

## Evaluation and Checkpoint Progress

### Evaluation protocol
For each model, we will evaluate every ordered pair of distinct domains, leaving
that model out of the reference pool on both domains. The evaluated model's
target responses will be used only after its prediction is formed. Our primary
metric is mean absolute prediction error in percentage points:
$$
\mathrm{MAE}_{\mathrm{pp}}
=\frac{100}{|\mathcal F|}\sum_{(m,s,t)\in\mathcal F}
  |\widehat W_{m,t}-W_{m,t}|,

$$
where $\mathcal F$ is the set of evaluated model/source/target combinations.
The pilot has six predictions per method: three held-out models and two transfer
directions. We will retain individual prediction errors and compare each method
with the raw baseline. With more reference models, we will examine the effect of
removing reference families. These six pilot predictions are dependent and will
not be treated as six independent replications.

### Implementation and validation completed
The group data layer provides corpus loading, seeded manifests, shared
normalization, and word-error counting. The local experiment bundle now also
contains Transformers and NeMo inference adapters, raw and ratio baselines,
count-based IRT, and the evaluation harness. The stages have been packaged as a
CPU-preparation job, a GPU inference array, and a CPU-evaluation job, with
per-job logs and resumable hypothesis caches. Twenty-eight automated offline
checks passed locally, including checks for invalid response matrices,
interrupted-run recovery, and predictions that remain unchanged when the held-out
model's target errors are altered.

A synthetic smoke run completed on Delta. It used three artificial systems and
four artificial utterances in each of two domains, with target error rates twice
source error rates. Ratio normalization obtained zero prediction MAE, while
direct source-WER transfer obtained 20.0 percentage points, as expected from that
construction. This is an implementation sanity check, not a real-speech result
or evidence that ratio normalization outperforms IRT. The smoke run also
successfully executed both IRT implementations and report generation.

### Pending real-data experiments
Environment setup and checkpoint downloads completed on Delta. The first pilot
submission was blocked by scheduled Slurm maintenance before any jobs received
IDs. Consequently, no real-corpus ASR WER or cross-dataset prediction errors are
reported at this checkpoint. The next output will be the three-model,
two-domain WER matrix and the raw, ratio, and 1D IRT prediction comparison.

## Limitations and Next Steps

The pilot leaves only two reference models per evaluated model, so latent
estimates may depend strongly on regularization. Shared training data or related
model families can also reduce the diversity of the reference pool. We will
therefore expand the pool and test sensitivity before interpreting latent
dimensions. The normalization policy removes fillers and thus defines a
particular scoring target, especially for conversational speech. Initial
utterance sampling is not balanced by speaker or duration; we will report data
summaries before drawing conclusions about whole corpora.

After the pilot, we plan to add LibriSpeech dev-other, more utterances and models,
and AMI headset recordings. Calibration choices will be fixed on development
data before final evaluation on LibriSpeech test-clean/test-other and the TED-LIUM
and AMI test partitions. We will report whether calibration improves target-WER
prediction, the conditions where it fails, and its dependence on the reference
pool, rather than presuming an improvement or a benefit from two dimensions.
