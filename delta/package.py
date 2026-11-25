"""Build a portable, allowlisted source bundle, without environments, data or credentials."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import tarfile
from pathlib import Path

FILES = ("README.md", "DELTA_QUICKSTART.md", "pyproject.toml", ".gitignore", ".gitattributes")
TREES = {"src": {".py"}, "tests": {".py", ".sh"}, "configs": {".json"},
         "docs": {".md"}, "delta": {".sh", ".sbatch", ".py", ".ps1"}}


def sources(root: Path):
    for name in FILES:
        yield root / name
    for folder, extensions in TREES.items():
        for path in sorted((root / folder).rglob("*")):
            relative = path.relative_to(root)
            if (path.is_file() and not path.is_symlink() and path.suffix in extensions
                    and "__pycache__" not in relative.parts and "logs" not in relative.parts
                    and path.name != "config.sh"
                    and not any(part.endswith(".egg-info") for part in relative.parts)):
                yield path


def build_package(root: Path, destination: Path) -> Path:
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    manifest = []
    try:
        with temporary.open("wb") as output:
            with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w") as archive:
                    for path in sources(root):
                        relative = path.relative_to(root).as_posix()
                        # Linux shell scripts must have LF endings even when built on Windows.
                        content = path.read_bytes().replace(b"\r\n", b"\n")
                        entry = tarfile.TarInfo(f"wercal-delta/{relative}")
                        entry.size = len(content)
                        entry.mode = 0o755 if path.suffix in {".sh", ".sbatch"} else 0o644
                        archive.addfile(entry, io.BytesIO(content))
                        manifest.append(f"{hashlib.sha256(content).hexdigest()}  {relative}\n")
                    content = "".join(manifest).encode()
                    entry = tarfile.TarInfo("wercal-delta/SHA256SUMS")
                    entry.size, entry.mode = len(content), 0o644
                    archive.addfile(entry, io.BytesIO(content))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    checksum = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_name(destination.name + ".sha256").write_text(
        f"{checksum}  {destination.name}\n", encoding="ascii")
    return destination


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root.parent / "wercal-delta.tar.gz")
    args = parser.parse_args()
    result = build_package(root, args.output)
    print(f"Bundle: {result}")
    print(f"Archive checksum: {result}.sha256")


if __name__ == "__main__":
    main()
