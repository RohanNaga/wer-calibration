#!/usr/bin/env bash
# bash delta/submit.sh configs/pilot_dev.json [--dry-run]
set -euo pipefail
export WERCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WERCAL_ROOT"
config="${1:-configs/pilot_dev.json}"
dry_run="${2:-}"
[[ -z "$dry_run" || "$dry_run" == --dry-run ]] || { echo 'Expected --dry-run'; exit 1; }
export WERCAL_CONFIG="$(realpath "$config")"
export WERCAL_HF_PYTHON="${WERCAL_HF_PYTHON:-$WERCAL_ROOT/.venv-hf/bin/python}"
export WERCAL_NEMO_PYTHON="${WERCAL_NEMO_PYTHON:-$WERCAL_ROOT/.venv-nemo/bin/python}"
export WERCAL_DATA_DIR="${WERCAL_DATA_DIR:?set persistent experiment storage}"
export HF_HOME="${HF_HOME:?set shared Hugging Face cache storage}"
: "${WERCAL_CPU_ACCOUNT:?set the CPU allocation (including -delta-cpu suffix)}"
: "${WERCAL_GPU_ACCOUNT:?set the GPU allocation (including -delta-gpu suffix)}"
: "${WERCAL_GPU_PARTITION:?set the GPU partition available to your allocation}"
for setting in "$WERCAL_CPU_ACCOUNT" "$WERCAL_GPU_ACCOUNT" "$WERCAL_DATA_DIR" "$HF_HOME"; do
    [[ "$setting" != *CHANGE_ME* ]] || { echo 'Replace CHANGE_ME values in delta/config.sh before submission.' >&2; exit 2; }
done
[[ "${WERCAL_MAX_PARALLEL:-2}" =~ ^[1-9][0-9]*$ ]] || { echo 'WERCAL_MAX_PARALLEL must be a positive integer.' >&2; exit 2; }
[[ "$WERCAL_DATA_DIR" == /* && "$HF_HOME" == /* ]] || { echo 'Storage paths must be absolute'; exit 1; }
[[ -x "$WERCAL_HF_PYTHON" && -x "$WERCAL_NEMO_PYTHON" ]] || { echo 'Run bash delta/run.sh setup first (both Python environments are required).' >&2; exit 2; }
[[ -f "$WERCAL_CONFIG" ]] || { echo 'Experiment JSON not found.' >&2; exit 2; }
mkdir -p delta/logs "$WERCAL_DATA_DIR" "$HF_HOME"
count="$("$WERCAL_HF_PYTHON" -c 'import sys; from wercal.config import load_config; print(len(load_config(sys.argv[1]).tasks))' "$WERCAL_CONFIG")"
phase="$("$WERCAL_HF_PYTHON" -c 'import sys; from wercal.config import load_config; print(load_config(sys.argv[1]).phase)' "$WERCAL_CONFIG")"
if [[ "$phase" == test && "${WERCAL_ALLOW_TEST:-0}" != 1 ]]; then
    echo 'Final-test submission requires WERCAL_ALLOW_TEST=1 after development settings are frozen.'; exit 1
fi
"$WERCAL_HF_PYTHON" -m wercal.experiment --config "$WERCAL_CONFIG" plan
if [[ "$dry_run" == --dry-run ]]; then
    echo "Would submit prepare -> GPU array 0-$((count-1)) -> evaluate; no jobs submitted."
    exit 0
fi
command -v sbatch >/dev/null 2>&1 || { echo 'sbatch is unavailable; submit on Delta.' >&2; exit 2; }
# Snapshot config at submission: later edits must not change queued jobs.
run_dir="$(mktemp -d "$WERCAL_ROOT/delta/logs/run_XXXXXXXX")"
printf 'stage\tjob_id\n' > "$run_dir/jobs.tsv"
trap 'echo "Submission stopped; any submitted jobs are recorded in $run_dir/jobs.tsv" >&2; cat "$run_dir/jobs.tsv" >&2' ERR
cp "$WERCAL_CONFIG" "$run_dir/config.json"
export WERCAL_CONFIG="$run_dir/config.json"
export WERCAL_ROOT WERCAL_CONFIG WERCAL_DATA_DIR HF_HOME WERCAL_HF_PYTHON WERCAL_NEMO_PYTHON
export PYTHONUNBUFFERED=1
# Only network transfer here; never instantiate ASR models on a login node.
cache_args=(--config "$WERCAL_CONFIG")
[[ "${WERCAL_ALLOW_TEST:-0}" == 1 ]] && cache_args+=(--allow-test)
"$WERCAL_HF_PYTHON" -m wercal.experiment "${cache_args[@]}" cache-models
prep="$(sbatch --parsable --export=ALL -A "$WERCAL_CPU_ACCOUNT" --output="$run_dir/%x_%j.out" delta/prepare.sbatch)"
prep="${prep%%;*}"
printf 'prepare\t%s\n' "$prep" >> "$run_dir/jobs.tsv"
infer="$(sbatch --parsable --export=ALL -A "$WERCAL_GPU_ACCOUNT" --partition="$WERCAL_GPU_PARTITION" \
    --gpus-per-node=1 --array="0-$((count-1))%${WERCAL_MAX_PARALLEL:-2}" --dependency="afterok:$prep" \
    --output="$run_dir/%x_%A_%a.out" delta/infer.sbatch)"
infer="${infer%%;*}"
printf 'inference\t%s\n' "$infer" >> "$run_dir/jobs.tsv"
evaluation="$(sbatch --parsable --export=ALL -A "$WERCAL_CPU_ACCOUNT" --dependency="afterok:$infer" \
    --output="$run_dir/%x_%j.out" delta/evaluate.sbatch)"
evaluation="${evaluation%%;*}"
printf 'evaluation\t%s\n' "$evaluation" >> "$run_dir/jobs.tsv"
printf 'prepare=%s inference=%s evaluate=%s\nlogs=%s\n' "$prep" "$infer" "$evaluation" "$run_dir"
