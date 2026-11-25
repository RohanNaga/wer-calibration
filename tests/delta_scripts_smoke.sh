#!/usr/bin/env bash
# Offline scheduler test: sbatch, Python, squeue and sacct are all mocks.
set -euo pipefail
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for file in "$SOURCE"/delta/*.sh "$SOURCE"/delta/*.sbatch; do
    bash -n "$file"
done
scratch_base="$(realpath "${TMPDIR:-/tmp}")"
scratch="$(mktemp -d "$scratch_base/wercal-shell-test.XXXXXXXX")"
cleanup() {
    local target
    target="$(realpath "$scratch")"
    [[ "$target" == "$scratch_base"/wercal-shell-test.* && "$target" != "$scratch_base" ]] || return 1
    rm -rf -- "$target"
}
trap cleanup EXIT
# A space in the project path exercises argument quoting.
project="$scratch/project with spaces"
mkdir -p "$project/delta" "$project/configs" "$scratch/bin"
cp "$SOURCE"/delta/*.sh "$SOURCE"/delta/*.sbatch "$project/delta/"
cp "$SOURCE/configs/pilot_dev.json" "$project/configs/"
export MOCK_ROOT="$scratch"
cat > "$scratch/bin/python" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$MOCK_ROOT/python-calls"
if [[ "$1" == -c ]]; then
    case "$2" in
        *'len('* ) echo 6 ;;
        *'.phase'* ) echo dev ;;
        *'.backend'* ) echo "${MOCK_BACKEND:-transformers}" ;;
    esac
fi
EOF
cat > "$scratch/bin/sbatch" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$MOCK_ROOT/submissions"
count="$(wc -l < "$MOCK_ROOT/submissions")"
if [[ "${MOCK_FAIL_INFER:-0}" == 1 && "$count" == 2 ]]; then exit 1; fi
printf '%s;mockcluster\n' "$((100 + count))"
EOF
cat > "$scratch/bin/squeue" <<'EOF'
#!/usr/bin/env bash
echo "squeue $*" >> "$MOCK_ROOT/status-calls"
EOF
cat > "$scratch/bin/sacct" <<'EOF'
#!/usr/bin/env bash
echo "sacct $*" >> "$MOCK_ROOT/status-calls"
EOF
chmod +x "$scratch/bin/"*
export PATH="$scratch/bin:$PATH"
export WERCAL_ROOT="$project"
export WERCAL_HF_PYTHON="$scratch/bin/python"
export WERCAL_NEMO_PYTHON="$scratch/bin/python"
export WERCAL_CPU_ACCOUNT='test-delta-cpu'
export WERCAL_GPU_ACCOUNT='test-delta-gpu'
export WERCAL_GPU_PARTITION='mockgpu'
export WERCAL_DATA_DIR="$scratch/data"
export HF_HOME="$scratch/hf"
export WERCAL_MAX_PARALLEL=2
cd "$project"
touch delta/config.sh
bash delta/run.sh submit --dry-run > "$scratch/dry-run"
[[ ! -f "$scratch/submissions" ]]
! grep -q cache-models "$scratch/python-calls"
bash delta/run.sh submit > "$scratch/submit-output"
[[ "$(wc -l < "$scratch/submissions")" == 3 ]]
grep -q -- '--array=0-5%2' "$scratch/submissions"
grep -q -- '--dependency=afterok:101' "$scratch/submissions"
grep -q -- '--dependency=afterok:102' "$scratch/submissions"
bash delta/run.sh status > "$scratch/status-output"
grep -q -- '--jobs=101,102,103' "$scratch/status-calls"
grep -q cache-models "$scratch/python-calls"
# Exercise both toolkit dispatch paths and every job-stage command.
export WERCAL_CONFIG="$project/configs/pilot_dev.json"
export SLURM_JOB_ID=100 SLURM_ARRAY_TASK_ID=4 SLURM_CPUS_PER_TASK=4
bash delta/prepare.sbatch
export MOCK_BACKEND=nemo
bash delta/infer.sbatch
bash delta/evaluate.sbatch
grep -q -- 'run-task --task-id 4 --device cuda:0' "$scratch/python-calls"
# A partial submission must retain the successful preparation job id.
rm "$scratch/submissions"
export MOCK_FAIL_INFER=1
if bash delta/run.sh submit > "$scratch/failed-output" 2>&1; then
    echo 'Expected inference submission failure' >&2; exit 1
fi
grep -q 'prepare' "$scratch/failed-output"
echo 'Delta shell smoke checks passed (no network, models or real Slurm jobs).'
