"""Long-term memory: pitfall catalog, feature cards and priors, kept as JSON files across runs and tasks.

Every entry records where it came from (dataset and split) and a version, so that
  * priors learned from a test set are never used when that test set is evaluated, and
  * entries based on features that were later fixed can be marked stale instead of silently reused.
"""
from __future__ import annotations

import json
from pathlib import Path


class LongTermMemory:
    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _read(self, name: str) -> list[dict]:
        path = self.folder / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else []

    def _write(self, name: str, entries: list[dict]) -> None:
        (self.folder / f"{name}.json").write_text(json.dumps(entries, indent=2, ensure_ascii=False))

    def pitfalls(self) -> list[dict]:
        return [p for p in self._read("pitfalls") if p.get("valid", True)]

    def add_pitfall(self, entry: dict) -> None:
        entries = [p for p in self._read("pitfalls") if p["id"] != entry["id"]]
        self._write("pitfalls", entries + [entry])

    def feature_cards(self) -> dict[str, dict]:
        return {c["family"]: c for c in self._read("feature_cards")}

    def task_card(self, task: str) -> dict:
        """What the label of a task means and which physics drives it (knowledge/task_cards.json)."""
        cards = self._read("task_cards")
        return cards.get(task, {}) if isinstance(cards, dict) else {}

    def task_cards(self) -> dict[str, dict]:
        cards = self._read("task_cards")
        return cards if isinstance(cards, dict) else {}

    def add_task_card(self, task: str, card: dict) -> None:
        """A new task's card (drafted with its first dataset, approved by a person); an existing card is never replaced."""
        cards = self.task_cards()
        if task in cards:
            raise ValueError(f"task card {task!r} exists already; change it by hand")
        self._write("task_cards", {**cards, task: card})

    def technique_cards(self) -> list[dict]:
        """When a technique (reverse augmentation, decision rule, ...) applies and how it is checked."""
        return self._read("technique_cards")

    def repair_programs(self) -> dict[str, dict]:
        """Repair programs written for earlier runs, by program id: status 'proposed' until a person has read one,
        'approved' afterwards. A proposed program may be used once, for the finding it was written for, and is
        recorded; an approved one may be reused for the same kind of finding."""
        entries = self._read("repair_programs")
        return {e["id"]: e for e in entries} if isinstance(entries, list) else {}

    def add_repair_program(self, entry: dict) -> None:
        entries = [e for e in self._read("repair_programs") if e["id"] != entry["id"]]
        self._write("repair_programs", entries + [entry])

    def version(self) -> str:
        """Hash of every knowledge file, recorded with a run so its decisions can be traced to the cards used."""
        import hashlib
        digest = hashlib.sha256()
        for path in sorted(self.folder.glob("*.json")):
            digest.update(path.name.encode() + path.read_bytes())
        return digest.hexdigest()[:12]

    def priors(self, task: str, exclude_datasets: set[str]) -> list[dict]:
        """Priors for ordering experiments; anything derived from a vaulted test set is left out."""
        return [p for p in self._read("priors")
                if p.get("task") == task and p.get("valid", True)
                and not set(p.get("source_datasets", [])) & exclude_datasets]

    def mark_stale(self, name: str, predicate, reason: str) -> int:
        entries, n = self._read(name), 0
        for e in entries:
            if e.get("valid", True) and predicate(e):
                e["valid"], e["stale_reason"], n = False, reason, n + 1
        self._write(name, entries)
        return n
