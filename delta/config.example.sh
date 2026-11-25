#!/usr/bin/env bash
# Copy to delta/config.sh and replace the values below. config.sh is not packaged or tracked.

# Use the CPU/GPU allocation names reported by `accounts` on Delta.
export WERCAL_CPU_ACCOUNT='CHANGE_ME-delta-cpu'
export WERCAL_GPU_ACCOUNT='CHANGE_ME-delta-gpu'
export WERCAL_GPU_PARTITION='gpuA100x4'

# Absolute shared project/scratch storage accessible from login and compute nodes.
export WERCAL_STORAGE='/CHANGE_ME/wercal'
export WERCAL_DATA_DIR="$WERCAL_STORAGE/data"
export HF_HOME="$WERCAL_STORAGE/huggingface"
export WERCAL_MAX_PARALLEL=2

# Load an available Python 3.11 module before setup. To have run.sh load it for you,
# uncomment this and use the exact module name from `module avail python`:
# export WERCAL_PYTHON_MODULE='python/CHANGE_ME'
export PYTHON='python3.11'

# Defaults to the three-model / two-dataset development pilot.
export WERCAL_EXPERIMENT='configs/pilot_dev.json'

# Set only after selecting and freezing settings on development data:
# export WERCAL_EXPERIMENT='configs/final_test.json'
# export WERCAL_ALLOW_TEST=1
