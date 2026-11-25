#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ $# -le 1 ]] || { echo 'Usage: bash delta/status.sh [RUN_DIR]' >&2; exit 2; }
run="${1:-}"
if [[ -z "$run" ]]; then
    # No whitespace splitting: run directories may live beneath paths containing spaces.
    for candidate in "$ROOT"/delta/logs/run_*; do
        [[ -f "$candidate/jobs.tsv" ]] || continue
        if [[ -z "$run" || "$candidate/jobs.tsv" -nt "$run/jobs.tsv" ]]; then
            run="$candidate"
        fi
    done
fi
[[ -n "$run" && -f "$run/jobs.tsv" ]] || { echo 'No recorded run found.' >&2; exit 1; }
printf 'Run: %s\n' "$run"
cat "$run/jobs.tsv"
ids="$(awk 'NR > 1 { if (n++) printf ","; printf "%s", $2 } END { print "" }' "$run/jobs.tsv")"
[[ -n "$ids" ]] || { echo 'No jobs were successfully submitted.'; exit 0; }
if command -v squeue >/dev/null 2>&1; then
    squeue --jobs="$ids" || true
fi
if command -v sacct >/dev/null 2>&1; then
    sacct --jobs="$ids" --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
fi
printf 'Logs: %s/*.out\n' "$run"
