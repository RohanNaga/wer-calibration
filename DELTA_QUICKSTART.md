# Delta experiment bundle

> **Status (2026-11-30):** kept for reference. No results came from Delta; every run used AWS (`aws/run.sh`).
> Start with [HANDOFF.md](HANDOFF.md).

This bundle includes the local, unpushed implementation. It contains source, experiment
configs, tests, and Delta scripts. It excludes virtual environments, data, Git history,
personal Delta settings, and credentials. No jobs have been submitted by packaging it.

## Transfer from Windows

The prebuilt archive is `wercal-delta.tar.gz`. To rebuild from this checkout, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\delta\package.ps1
```

Upload the archive with your existing Delta login:

```powershell
scp wercal-delta.tar.gz <user>@login.delta.ncsa.illinois.edu:~/
ssh <user>@login.delta.ncsa.illinois.edu
```

## On Delta

Extract in a directory where `wercal-delta` does not already contain another experiment:

```bash
tar -xzf ~/wercal-delta.tar.gz
cd wercal-delta
sha256sum -c SHA256SUMS
cp delta/config.example.sh delta/config.sh
nano delta/config.sh
```

Fill in the CPU/GPU account names from `accounts` and a shared storage path. The template
marks required edits with `CHANGE_ME`. Choose an accessible GPU partition with `sinfo`.
Use `module avail python` to find Python 3.11; load it in your shell, or set
`WERCAL_PYTHON_MODULE` to that exact module name in `delta/config.sh`. Set `PYTHON` to
the Python 3.11 executable. Then:

```bash
bash delta/run.sh setup
bash delta/run.sh smoke
bash delta/run.sh plan
bash delta/run.sh submit --dry-run
bash delta/run.sh submit
bash delta/run.sh status
```

`setup` installs separate Transformers and NeMo environments; it does not submit jobs.
`smoke` uses synthetic transcripts on CPU; its numbers are not benchmark results.
`plan` lists the six pilot tasks. `submit --dry-run` validates settings and lists the plan
without downloading checkpoints or submitting jobs. Actual submission downloads and pins
checkpoints on the login node, then schedules:

```text
CPU preparation -> GPU inference array (six pilot tasks) -> CPU evaluation
```

All inference runs on Slurm GPU nodes. CPU preparation needs network access to Hugging Face.
Check CUDA/PyTorch compatibility in a GPU allocation before a full run; the scripts have
been tested locally with simulated ASR/Slurm, not against your live Delta allocation.

Logs and recorded job IDs are in `delta/logs/run_*/`. `status` shows the latest run;
`bash delta/run.sh status delta/logs/run_XXXXXXXX` selects an older run. Reports are in
`$WERCAL_DATA_DIR/pilot_dev-*/evaluation/`:

- `wer.csv`: WER for every model/domain.
- `predictions.csv`: held-out cross-domain predictions and errors in percentage points.
- `summary.csv`: MAE by method.
- `provenance.json`: exact config, inputs, and run information.

The default is three fixed ASR models and 100 utterances each from LibriSpeech dev-clean
and TED-LIUM dev. Change `WERCAL_EXPERIMENT` in `delta/config.sh` to select
`configs/expanded_dev.json` later. Final-test runs require explicitly setting
`WERCAL_ALLOW_TEST=1` after development choices are frozen.

Completed inference caches are reusable on resubmission. If a previous process was killed,
confirm its job is no longer running before removing a stale `.lock` file. Downstream jobs
with failed `afterok` dependencies may need to be canceled separately; see `status`.

See [docs/experiments.md](docs/experiments.md) for the protocol, individual-stage commands,
reference-family ablations, AMI overlap policy, and reproducibility limitations.
