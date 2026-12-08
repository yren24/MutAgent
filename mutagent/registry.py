"""Experiment registry: one JSON line per experiment with its configuration, code version and results."""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path


def code_version(files: list[str | Path]) -> dict:
    """Git commit if available, plus SHA-256 of the scripts that produced the numbers."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    hashes = {str(f): hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for f in files if Path(f).exists()}
    return {"git_commit": commit, "file_sha256": hashes}


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


class ExperimentRegistry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, kind: str, config: dict, version: dict, results: dict) -> str:
        entry = {"id": config_hash(config), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind,
                 "config": config, "code_version": version, "results": results}
        with self.path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        return entry["id"]

    def find(self, config: dict) -> list[dict]:
        if not self.path.exists():
            return []
        key = config_hash(config)
        return [e for e in map(json.loads, self.path.read_text().splitlines()) if e["id"] == key]
