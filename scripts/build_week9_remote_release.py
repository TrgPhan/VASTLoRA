"""Freeze the current runtime sources in a standalone Git snapshot for SSH upload."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PATHS = ["src", "scripts", "configs", "tests", "pyproject.toml", ".gitignore",
         "VAST_LoRA_Research_Guide_12_Weeks.md", "RIFT_LoRA_Research_Guide_12_Weeks.md",
         "docs/week9/week9_7b_remote_runbook_vi.md"]
SUFFIXES = {".py", ".json", ".toml", ".txt", ".sh", ".md", ".ps1", ".yaml", ".yml", ".csv", ".jsonl"}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def source_files(root):
    raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z",
                                   "--cached", "--others", "--exclude-standard", "--", *PATHS])
    paths = sorted(set(p.decode("utf-8") for p in raw.split(b"\0") if p))
    for name in paths:
        path = root / name
        if not path.is_file():
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Refusing external source path: {name}")
        if path.name == "kaggle.json" or ".egg-info" in name or "__pycache__" in name:
            continue
        if path.suffix not in SUFFIXES and path.name != ".gitignore":
            continue
        yield name, path


def build_release(root, output):
    root, output = root.resolve(), output.resolve()
    with tempfile.TemporaryDirectory(prefix="rift-release-") as temporary:
        snapshot = Path(temporary) / "snapshot"
        snapshot.mkdir()
        hashes = {}
        for name, source in source_files(root):
            destination = snapshot / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            hashes[name] = hashlib.sha256(destination.read_bytes()).hexdigest()
        manifest = {
            "source_commit": git(root, "rev-parse", "HEAD"),
            "source_worktree_dirty": bool(git(root, "status", "--porcelain")),
            "scope": "Current working-tree snapshot for development pilot; not historical clean confirmation",
            "files_sha256": hashes,
        }
        (snapshot / "release_source_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        git(snapshot, "init", "-q")
        git(snapshot, "config", "core.autocrlf", "false")
        git(snapshot, "config", "core.filemode", "false")
        git(snapshot, "add", ".")
        git(snapshot, "-c", "user.name=RIFT pilot snapshot", "-c", "user.email=pilot@localhost",
            "-c", "commit.gpgsign=false", "commit", "-qm", "Freeze Week9 7B pilot runtime")
        commit = git(snapshot, "rev-parse", "HEAD")
        release_id = "rift-week9-7b-" + commit[:12]
        destination = output / release_id
        destination.mkdir(parents=True, exist_ok=False)
        archive = destination / "source.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(snapshot, arcname=release_id)
        metadata = {
            "release_id": release_id, "snapshot_commit": commit,
            "archive": str(archive), "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "source_commit": manifest["source_commit"], "source_worktree_dirty": manifest["source_worktree_dirty"],
            "file_count": len(hashes),
        }
        (destination / "release.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/week9_7b_releases")
    args = parser.parse_args()
    print(json.dumps(build_release(ROOT, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
