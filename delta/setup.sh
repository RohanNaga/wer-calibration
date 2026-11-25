#!/usr/bin/env bash
# Run on a login node using an available Python 3.11 interpreter.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3.11}"
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Load Python 3.11 or set PYTHON to its executable before setup"'
"$PYTHON" -m venv .venv-hf
.venv-hf/bin/python -m pip install -e '.[dev,asr]'
"$PYTHON" -m venv .venv-nemo
.venv-nemo/bin/python -m pip install -e '.[nemo]'
mkdir -p delta/logs
.venv-hf/bin/python -m pip freeze > delta/environment-hf.txt
.venv-nemo/bin/python -m pip freeze > delta/environment-nemo.txt
echo 'Environments ready. Run bash delta/run.sh plan, then bash delta/run.sh submit --dry-run.'
