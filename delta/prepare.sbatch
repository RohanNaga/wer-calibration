#!/usr/bin/env bash
#SBATCH --job-name=wercal_prepare
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${WERCAL_ROOT:?submit using delta/submit.sh}"
echo "host=$(hostname) job=${SLURM_JOB_ID} start=$(date -Is)"
args=(--config "${WERCAL_CONFIG}")
[[ "${WERCAL_ALLOW_TEST:-0}" == 1 ]] && args+=(--allow-test)
"${WERCAL_HF_PYTHON}" -m wercal.experiment "${args[@]}" prepare
echo "end=$(date -Is)"
