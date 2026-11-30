# Running the experiments

> **Status (2026-11-30):** kept for reference. No results came from Delta; every run used AWS (`aws/run.sh`).
> Start with [HANDOFF.md](../HANDOFF.md).

For the portable archive and single-command Delta launcher, see
[DELTA_QUICKSTART.md](../DELTA_QUICKSTART.md). Use `bash delta/run.sh setup`,
`bash delta/run.sh submit --dry-run`, `bash delta/run.sh submit`, and
`bash delta/run.sh status` after editing `delta/config.sh` from its example.

The first experiment uses three frozen checkpoints (Whisper base.en, wav2vec2 base 960h,
and Parakeet TDT 0.6B v2), 100 LibriSpeech dev-clean utterances, and 100 TED-LIUM development
utterances. `configs/pilot_dev.json` defines six inference tasks. Checkpoint selection here
is a runnable starting point, not a measured comparison or a claim about the best models.

## Local development

Use Python 3.11 for the ASR environments, particularly NeMo. The lightweight offline tests
also work without installing torch, transformers, or NeMo. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e '.[dev]'
python -m pytest -m 'not network' -q
python -m wercal.experiment --config configs/pilot_dev.json plan
python -m wercal.smoke
```

The smoke command creates synthetic transcripts, scores them with the real scorer, runs all
four calibration methods, and writes CSV reports. It does not download data, load ASR
models, or test GPU inference. Its outputs are explicitly synthetic.

The existing corpus integration tests are marked `network`. Run them explicitly with
`python -m pytest -m network -q` when downloads are wanted.

For actual local inference, install `.[asr]` in a Python 3.11 environment. Install `.[nemo]`
in a separate Python 3.11 environment for Parakeet. Both environments need this repository
installed editable and must use the same `WERCAL_DATA_DIR` and `HF_HOME`.

```bash
# Use shared absolute storage paths suitable for your machine.
export WERCAL_DATA_DIR=/absolute/path/wercal-data
export HF_HOME=/absolute/path/huggingface-cache
python -m wercal.experiment --config configs/pilot_dev.json cache-models
python -m wercal.experiment --config configs/pilot_dev.json prepare
python -m wercal.experiment --config configs/pilot_dev.json run-task --task-id 0 --device cpu
# Run ids 1, 2, 3 in the HF environment; ids 4, 5 in the NeMo environment.
python -m wercal.experiment --config configs/pilot_dev.json evaluate
```

`plan` lists task ids and backends, creates no directories, and performs no downloads.
Models are the outer loop and datasets are the inner loop. In PowerShell, set environment
variables with `$env:WERCAL_DATA_DIR = 'D:\path\to\data'` and `$env:HF_HOME = 'D:\path\to\cache'`.
The example `run-task` is only one task: evaluation requires every task to finish.
`--device cuda:0` explicitly requests a GPU and fails if CUDA is unavailable.

## Delta

The scripts follow the logging and job-array pattern in the earlier HW3 setup, with separate
CPU/GPU allocations and separate HF/NeMo environments. They do not reuse HW3's Python 3.9
or CPU-only PyTorch installation.

1. Copy this checkout to Delta and log in with
   `ssh <user>@login.delta.ncsa.illinois.edu`.
2. Inspect the available software (`module avail`) and load an available Python 3.11 module.
   Set `PYTHON` to that interpreter if it is not named `python3.11`.
3. Run `bash delta/setup.sh`. This installs both environments and records `pip freeze` files.
4. Set storage and allocation variables, inspect the dry run, then submit:

```bash
export WERCAL_CPU_ACCOUNT='<your-account>-delta-cpu'
export WERCAL_GPU_ACCOUNT='<your-account>-delta-gpu'
export WERCAL_GPU_PARTITION='gpuA100x4'
export WERCAL_DATA_DIR='/absolute/shared/path/wercal-data'
export HF_HOME='/absolute/shared/path/huggingface-cache'
export WERCAL_MAX_PARALLEL=2
bash delta/submit.sh configs/pilot_dev.json --dry-run
bash delta/submit.sh configs/pilot_dev.json
```

Use the allocation names returned by Delta's `accounts` command, and check partitions with
`sinfo`. The partition is configurable; the scripts do not assume your allocation has access
to a particular GPU type. Setup requires compatible CUDA PyTorch wheels and the cluster's
NVIDIA driver; verify CUDA in a GPU allocation before a full run. No local check can verify
that compatibility or Slurm/account access.

Submission snapshots the JSON config and downloads model checkpoints without loading them
on the login node. The default config requests `main`; `cache-models` resolves it to an
immutable commit and preserves that resolution across retries in `models.json`. Then the
dependency chain is:

```text
CPU prepare (manifests + audio) -> GPU array (ASR + scoring) -> CPU evaluation
```

All GPU inference uses the downloaded model cache in offline mode. CPU preparation needs
Hugging Face network access to stream corpora. If that is unavailable on your compute node,
prepare the same config on a network-enabled transfer/preparation host with shared storage
before submission. It will reuse those staged files. Do not run ASR inference on a login node.

Logs are under `delta/logs/run_*/`, with job and array-task IDs in filenames. Use
`squeue -u "$USER"`, `sacct -j <job-id> --format=JobID,State,ExitCode,Elapsed,MaxRSS`, and
`tail -f delta/logs/run_*/wercal_asr_<array-id>_<task-id>.out` to inspect progress.
If a dependency fails, downstream `afterok` jobs will not run. Fix the failed task and
resubmit; completed hypotheses are reused. A SIGKILL/node failure can leave a `.lock` file:
remove that specific lock only after confirming its writer/job is no longer running.

## Output contract and reproducibility

Each config writes under `WERCAL_DATA_DIR/<name>-<config-hash>/`, containing:

- `experiment.json`: the exact experiment definition.
- `models.json`: requested and resolved checkpoint revisions.
- `manifests/`: fixed utterance IDs, references, word counts, sampling metadata and hashes.
- `audio/`: selected clips staged as mono 16 kHz floating-point WAV, shared by all models.
- `hyps/`: raw transcripts, inference versions and manifest/decoding identity metadata.
- `responses/`: per-utterance substitution/deletion/insertion counts and integrity metadata.
- `evaluation/wer.csv`: corpus WER per model and domain, stored as a fraction.
- `evaluation/predictions.csv`: each held-out model/source/target/method prediction and
  absolute error in percentage points, plus reference group and source ability/ratio.
- `evaluation/summary.csv`: mean absolute prediction error in percentage points and fold count.
- `evaluation/provenance.json`: config, response hashes, time, Python and Git state.

A changed config gets a different directory. Each batch replaces the hypothesis file
atomically, allowing interrupted inference to resume without partially written JSON. Invalid,
missing, duplicate, or unbalanced responses fail rather than being dropped from evaluation.
An empty ASR transcript is a valid all-deletion outcome, not a missing prediction.

Seeded manifests scan the full split before sampling, so even a 100-utterance pilot may stream
substantial data. They fail if fewer than the requested number of scorable utterances exist.
The audio stage scans again but decodes/writes only selected clips. Dataset Hub contents are
not revision-pinned by the existing corpus registry: preserve the generated manifests/audio
for exact reruns. The code verifies normalized references when fetching selected audio.

## Statistical protocol

Each corpus/split is a domain, including clean and other conditions as separate domains.
Evaluation covers all ordered pairs of distinct configured domains for every held-out model.
With three models and two domains, this is six predictions per method.

- `raw`: use held-out source corpus WER directly as the target prediction.
- `ratio`: source WER divided by the arithmetic mean of reference-model source WERs,
  multiplied by the corresponding reference-model target average.
- `irt1d`: regularized binomial Rasch model of correct reference words
  (`n_ref - sub - del`) plus a separate Poisson insertion model with `n_ref` exposure.
- `irt2d`: the same count construction with two model abilities and learned item loadings.
  This is an exploratory regularized MIRT model; axes have no inherent interpretation.

WER is always total errors divided by total reference words. It is never the average of
utterance WERs and is never clipped to 100%. IRT fits item parameters using reference models
on source and target, then holds them fixed and estimates the evaluated model's abilities
using only its source counts. Target item IDs and word counts come from a reference model;
the held-out model's target errors are used only to calculate prediction error.

IRT uses deterministic initialization and L2 regularization, including a first-axis loading
prior for MIRT. Optimization failures are explicit errors. Hyperparameters, checkpoint lists,
normalization, sampling, and any decision to use 2D must be selected on development data.
Two reference models in the pilot are enough to exercise the code, but not to establish stable
latent dimensions or strong statistical conclusions. The summary is a descriptive macro mean
over folds; it does not include confidence intervals or significance claims.

Run `evaluate --ablate-families` to remove each model family from the reference pool in turn.
It writes a separate `evaluation_ablations/` report. Groups with fewer than two remaining
references are recorded in `skipped.json`; do not treat their absence as success. For a more
useful sensitivity analysis, use the five-model expanded development config.

## Expansion and final evaluation

`configs/expanded_dev.json` adds more models, dev-other, and AMI IHM, with 500 utterances per
domain and exploratory 2D IRT. AMI uses the upstream headset segments and transcripts as given,
including segments that overlap other speakers; there is no overlap exclusion, diarization,
or meeting concatenation. Document this policy in the report. The existing normalizer removes
fillers and nonspoken markers on both reference and hypothesis, including filler-only clips.

`configs/final_test.json` is a starting template. Copy the model list and methods selected on
development data, use the resolved checkpoint hashes from `models.json`, and fix regularization
before running it. Do not use final-test prediction errors to choose settings. All non-plan
test commands require `--allow-test`; Delta submission requires `WERCAL_ALLOW_TEST=1`.

## API references

- [Transformers 4.57 ASR pipelines](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/pipelines)
- [NVIDIA Parakeet checkpoint and NeMo inference](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
- [Delta running jobs](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/running_jobs.html)
