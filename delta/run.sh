#!/usr/bin/env bash
# Single entry point: bash delta/run.sh setup|plan|submit|status|smoke
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
usage() {
    cat <<'EOF'
Usage: bash delta/run.sh COMMAND [OPTIONS]
  setup                 Install the HF and NeMo environments (no jobs submitted)
  plan                  List inference tasks without downloading data/models
  submit [--dry-run]    Launch prepare -> inference array -> evaluation
  status [RUN_DIR]      Show recorded jobs from the latest or specified run
  smoke                 Run synthetic offline scoring/calibration on a CPU

Copy delta/config.example.sh to delta/config.sh and fill in your allocations/storage.
Override its location with WERCAL_ENV_FILE. All experiment settings are in the JSON
named by WERCAL_EXPERIMENT (default configs/pilot_dev.json).
EOF
}
command="${1:-help}"
[[ $# -eq 0 ]] || shift
case "$command" in
    help|-h|--help) usage; exit 0 ;;
    setup|plan|submit|status|smoke) ;;
    *) usage >&2; exit 2 ;;
esac
if [[ "$command" == status ]]; then
    exec bash delta/status.sh "$@"
fi
config="${WERCAL_ENV_FILE:-$ROOT/delta/config.sh}"
if [[ ! -f "$config" ]]; then
    echo 'First: cp delta/config.example.sh delta/config.sh, then edit delta/config.sh.' >&2
    exit 2
fi
# shellcheck source=/dev/null
source "$config"
if [[ -n "${WERCAL_PYTHON_MODULE:-}" ]]; then
    type module >/dev/null 2>&1 || { echo 'module command unavailable; load Python in your login shell.' >&2; exit 2; }
    module load "$WERCAL_PYTHON_MODULE"
fi
case "$command" in
    setup)
        [[ $# -eq 0 ]] || { usage >&2; exit 2; }
        exec bash delta/setup.sh ;;
    plan)
        [[ $# -eq 0 ]] || { usage >&2; exit 2; }
        exec "${WERCAL_HF_PYTHON:-$ROOT/.venv-hf/bin/python}" -m wercal.experiment \
            --config "${WERCAL_EXPERIMENT:-configs/pilot_dev.json}" plan ;;
    submit)
        [[ $# -le 1 && ( $# -eq 0 || "$1" == --dry-run ) ]] || { usage >&2; exit 2; }
        exec bash delta/submit.sh "${WERCAL_EXPERIMENT:-configs/pilot_dev.json}" "$@" ;;
    smoke)
        [[ $# -eq 0 ]] || { usage >&2; exit 2; }
        exec "${WERCAL_HF_PYTHON:-$ROOT/.venv-hf/bin/python}" -m wercal.smoke ;;
esac
