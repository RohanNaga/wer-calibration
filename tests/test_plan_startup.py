"""Planning and Slurm metadata lookups must work without importing the ASR/data stack."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_planning_and_task_metadata_use_only_the_standard_library(tmp_path):
    code = r'''
import importlib.abc
import sys

class BlockHeavyImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {
            'torch', 'torchaudio', 'transformers', 'nemo', 'datasets', 'huggingface_hub',
            'numpy', 'pandas', 'pyarrow', 'scipy', 'soundfile', 'jiwer', 'whisper_normalizer'
        }:
            raise AssertionError('Planning must not import ' + fullname)

sys.meta_path.insert(0, BlockHeavyImports())
from wercal.config import load_config
config = load_config('configs/pilot_dev.json')
assert len(config.tasks) == 6
assert config.tasks[4][0].backend == 'nemo'
from wercal.experiment import main
main(['--config', 'configs/pilot_dev.json', 'plan'])
'''
    environment = dict(os.environ, WERCAL_DATA_DIR=str(tmp_path / "must-not-exist"))
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=environment,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "pilot_dev" in result.stdout and "nvidia/parakeet" in result.stdout
    assert not (tmp_path / "must-not-exist").exists()
