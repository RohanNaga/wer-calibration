"""The distribution must contain local source and Linux scripts, without local state."""

import hashlib
import importlib.util
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("delta_package", ROOT / "delta/package.py")
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


def test_bundle_contains_source_checksums_and_portable_scripts(tmp_path):
    # Simulate local credentials, logs and caches next to real source files.
    root = tmp_path / "source"
    root.mkdir()
    for name in package.FILES:
        (root / name).write_text("portable\n", encoding="utf-8")
    for name in ("src/wercal/local.py", "tests/test_local.py", "configs/pilot_dev.json", "docs/run.md"):
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("source\n")
    shell = root / "delta/run.sh"
    shell.parent.mkdir()
    shell.write_bytes(b"#!/usr/bin/env bash\r\necho test\r\n")
    private = ["delta/config.sh", "delta/logs/config.json", "src/wercal/__pycache__/local.pyc",
               "src/wercal.egg-info/secret.py", ".env", ".git/config", "data/private.json"]
    for name in private:
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("SECRET")
    output = package.build_package(root, tmp_path / "bundle.tar.gz")
    first = output.read_bytes()
    assert output.with_name(output.name + ".sha256").read_text().startswith(hashlib.sha256(first).hexdigest())
    with tarfile.open(output) as archive:
        names = set(archive.getnames())
        assert "wercal-delta/src/wercal/local.py" in names
        assert all(f"wercal-delta/{name}" not in names for name in private)
        entry = archive.getmember("wercal-delta/delta/run.sh")
        assert entry.mode == 0o755
        assert b"\r" not in archive.extractfile(entry).read()
        checksum_lines = archive.extractfile("wercal-delta/SHA256SUMS").read().decode().splitlines()
        for line in checksum_lines:
            expected, relative = line.split("  ", 1)
            assert hashlib.sha256(archive.extractfile(f"wercal-delta/{relative}").read()).hexdigest() == expected
    package.build_package(root, output)
    assert output.read_bytes() == first  # same source produces exactly the same archive


def test_real_source_bundle_has_all_launch_stages(tmp_path):
    output = package.build_package(ROOT, tmp_path / "real.tar.gz")
    with tarfile.open(output) as archive:
        names = set(archive.getnames())
        for required in ("delta/run.sh", "delta/config.example.sh", "delta/setup.sh", "delta/submit.sh",
                         "delta/prepare.sbatch", "delta/infer.sbatch", "delta/evaluate.sbatch",
                         "delta/status.sh", "src/wercal/experiment.py", "src/wercal/asr/runner.py",
                         "configs/pilot_dev.json", "DELTA_QUICKSTART.md"):
            assert f"wercal-delta/{required}" in names
        assert not any(".venv" in name or "__pycache__" in name or "/.git/" in name for name in names)
