#!/usr/bin/env bash
# Resource partition and GPUs are supplied by submit.sh.
#SBATCH --job-name=wercal_asr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${WERCAL_ROOT:?submit using delta/submit.sh}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
echo "host=$(hostname) job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID} start=$(date -Is)"
# Determine the toolkit without importing either toolkit in the other environment.
backend="$("${WERCAL_HF_PYTHON}" -c 'import sys; from wercal.config import load_config; print(load_config(sys.argv[1]).tasks[int(sys.argv[2])][0].backend)' "${WERCAL_CONFIG}" "${SLURM_ARRAY_TASK_ID}")"
python="${WERCAL_HF_PYTHON}"
[[ "$backend" == nemo ]] && python="${WERCAL_NEMO_PYTHON}"
args=(--config "${WERCAL_CONFIG}")
[[ "${WERCAL_ALLOW_TEST:-0}" == 1 ]] && args+=(--allow-test)
"$python" -m wercal.experiment "${args[@]}" run-task --task-id "${SLURM_ARRAY_TASK_ID}" --device cuda:0
echo "end=$(date -Is)"
