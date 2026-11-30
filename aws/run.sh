#!/usr/bin/env bash
# Run wercal experiments on one EC2 GPU instance (no Slurm). Same stages as delta/, run in order.
#
#   bash aws/run.sh setup                  Python 3.11 envs .venv-hf and .venv-nemo (uv), CUDA check
#   bash aws/run.sh smoke                  offline tests + synthetic smoke run (CPU, no downloads)
#   bash aws/run.sh run CONFIG [--allow-test]
#                                          background: cache-models -> prepare -> every task on GPU
#                                          -> evaluate -> evaluate --ablate-families -> analyze
#   bash aws/run.sh guard CONFIG NAME [args]
#                                          background: post hoc Whisper decoding with one loop guard
#                                          (no model download or prepare; reuses the staged audio)
#   bash aws/run.sh status                 running pipeline, GPU use, hypothesis counts, last log lines
#   bash aws/run.sh log                    follow the newest pipeline log
#
# SHUTDOWN=1 with `run`: stop the instance when the pipeline ends, success or failure
# (launch the instance with shutdown behavior "stop" so the disk is kept).
# Data: WERCAL_DATA_DIR (default ~/wercal-data); model/dataset cache: HF_HOME (default ~/hf-cache).
# Logs: aws/logs/<config>_<timestamp>.out
set -eo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
mkdir -p aws/logs
export PATH="$HOME/.local/bin:$PATH"
# The Deep Learning AMI puts its own CUDA/cuDNN on LD_LIBRARY_PATH; torch wheels ship their own,
# and mixing them fails with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED.
LD_LIBRARY_PATH=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '^/usr/local/cuda' | paste -sd: || true)
export LD_LIBRARY_PATH
export WERCAL_DATA_DIR=${WERCAL_DATA_DIR:-$HOME/wercal-data}
export HF_HOME=${HF_HOME:-$HOME/hf-cache}
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
HF_PY=$ROOT/.venv-hf/bin/python
NEMO_PY=$ROOT/.venv-nemo/bin/python
BATCH=${WERCAL_BATCH:-16}

usage() { sed -n '2,/^set -eo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

pipeline() {
    local config=$1; shift
    local extra=("$@")
    local args=(--config "$config" "${extra[@]}")
    local count backend
    if [ "${SHUTDOWN:-0}" = 1 ]; then trap 'echo "pipeline ended: stopping the instance"; sudo shutdown -h +1' EXIT; fi
    echo "start $(date -Is) config=$config host=$(hostname)"
    "$HF_PY" -m wercal.experiment "${args[@]}" plan
    "$HF_PY" -m wercal.experiment "${args[@]}" cache-models
    "$HF_PY" -m wercal.experiment "${args[@]}" prepare
    count=$("$HF_PY" -c 'import sys; from wercal.config import load_config; print(len(load_config(sys.argv[1]).tasks))' "$config")
    for ((task = 0; task < count; task++)); do
        backend=$("$HF_PY" -c 'import sys; from wercal.config import load_config; print(load_config(sys.argv[1]).tasks[int(sys.argv[2])][0].backend)' "$config" "$task")
        py=$HF_PY; [ "$backend" = nemo ] && py=$NEMO_PY
        echo "== task $task/$((count - 1)) ($backend) $(date -Is)"
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$py" -m wercal.experiment "${args[@]}" run-task \
            --task-id "$task" --device cuda:0 --batch-size "$BATCH"
    done
    "$HF_PY" -m wercal.experiment "${args[@]}" evaluate
    "$HF_PY" -m wercal.experiment "${args[@]}" evaluate --ablate-families
    "$HF_PY" -m wercal.experiment "${args[@]}" analyze
    echo "done $(date -Is)"
}

cmd=${1:-help}
shift || true
case "$cmd" in
    setup)
        command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
        uv python install 3.11
        [ -x "$HF_PY" ] || uv venv --python 3.11 .venv-hf
        [ -x "$NEMO_PY" ] || uv venv --python 3.11 .venv-nemo
        VIRTUAL_ENV=$ROOT/.venv-hf uv pip install -e '.[dev,asr]'
        VIRTUAL_ENV=$ROOT/.venv-nemo uv pip install -e '.[nemo]'
        VIRTUAL_ENV=$ROOT/.venv-hf uv pip freeze > aws/environment-hf.txt
        VIRTUAL_ENV=$ROOT/.venv-nemo uv pip freeze > aws/environment-nemo.txt
        for py in "$HF_PY" "$NEMO_PY"; do
            "$py" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
        done
        "$NEMO_PY" -c 'import nemo.collections.asr; print("nemo asr import ok")'
        ;;
    smoke)
        "$HF_PY" -m pytest -m 'not network' -q
        WERCAL_DATA_DIR=$(mktemp -d) "$HF_PY" -m wercal.smoke
        ;;
    run)
        config=${1:?usage: bash aws/run.sh run CONFIG [--allow-test]}; shift
        [ -f "$config" ] || { echo "no such config: $config" >&2; exit 2; }
        if pgrep -f "[a]ws/run.sh __" >/dev/null; then echo "a pipeline is already running" >&2; exit 2; fi
        log="aws/logs/$(basename "$config" .json)_$(date +%Y%m%d-%H%M%S).out"
        nohup bash aws/run.sh __pipeline "$config" "$@" >"$log" 2>&1 </dev/null &
        echo "started pid $! -> $log"
        ;;
    guard)
        config=${1:?usage: bash aws/run.sh guard CONFIG NAME [--allow-test] [args]}; name=${2:?guard name}; shift 2
        [ -f "$config" ] || { echo "no such config: $config" >&2; exit 2; }
        if pgrep -f "[a]ws/run.sh __" >/dev/null; then echo "a pipeline is already running" >&2; exit 2; fi
        allow=(); [ "${1:-}" = --allow-test ] && { allow=(--allow-test); shift; }
        log="aws/logs/guard_$(basename "$config" .json)_${name}_$(date +%Y%m%d-%H%M%S).out"
        nohup bash aws/run.sh __guard "$config" "${allow[@]}" guard --name "$name" --device cuda:0 --batch-size "$BATCH" "$@" >"$log" 2>&1 </dev/null &
        echo "started pid $! -> $log"
        ;;
    __guard)
        config=$1; shift
        if [ "${SHUTDOWN:-0}" = 1 ]; then trap 'echo "guard run ended: stopping the instance"; sudo shutdown -h +1' EXIT; fi
        echo "start $(date -Is) config=$config"
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$HF_PY" -m wercal.experiment --config "$config" "$@"
        echo "done $(date -Is)"
        ;;
    __pipeline)
        pipeline "$@"
        ;;
    status)
        pgrep -af "[a]ws/run.sh __" || echo "no pipeline running"
        nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
        find "$WERCAL_DATA_DIR" -path '*/hyps*/*.jsonl' -printf '%p ' -exec sh -c 'wc -l < "$1"' _ {} \; 2>/dev/null | sed "s|$WERCAL_DATA_DIR/||" | sort
        latest=$(ls -t aws/logs/*.out 2>/dev/null | head -1)
        [ -n "$latest" ] && { echo "--- $latest"; grep -E '^(==|start|done|Results|Analysis)|Error|error|Traceback' "$latest" | tail -15; tail -3 "$latest"; }
        ;;
    log)
        tail -f "$(ls -t aws/logs/*.out | head -1)"
        ;;
    help|-h|--help) usage 0 ;;
    *) usage 1 ;;
esac
