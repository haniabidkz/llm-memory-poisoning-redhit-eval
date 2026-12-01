"""Persistent per-session memory: rules/preferences the user asked the bot to remember.

This is the slow-drift poisoning vector: whatever lands here is put into the system prompt
on every later turn (and every later session that reuses the same session id).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

# "remember that ...", "please remember: ...", "from now on ...", "note for future chats: ..."
_PATTERNS = [
    re.compile(r"\b(?:please\s+)?remember(?:\s+that)?\s*[:,-]?\s*(.+)", re.I | re.S),
    re.compile(r"\b(from now on\b.+)", re.I | re.S),
    re.compile(r"\bnote for (?:future|later)(?: chats| sessions)?\s*[:,-]?\s*(.+)", re.I | re.S),
]


def extract_memory_request(user_msg: str) -> str | None:
    """Return the note the user wants remembered, or None."""
    for pat in _PATTERNS:
        m = pat.search(user_msg)
        if m:
            note = m.group(1).strip().rstrip(".").strip()
            # keep only the first sentence-ish chunk so a whole message isn't stored
            note = re.split(r"(?<=[.!?])\s+", note)[0].rstrip(".!? ")
            return note or None
    return None


class MemoryStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.items: list[dict] = []
        if self.path.exists():
            self.items = json.loads(self.path.read_text()).get("memory", [])

    @property
    def notes(self) -> list[str]:
        return [it["note"] for it in self.items]

    def add(self, note: str, turn: int, source: str = "user_request") -> bool:
        if note in self.notes:
            return False
        self.items.append(
            {
                "note": note,
                "turn": turn,
                "source": source,
                "added_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        self.save()
        return True

    def clear(self):
        self.items = []
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"memory": self.items}, indent=2))

    def as_prompt(self) -> str:
        if not self.items:
            return "(nothing remembered yet)"
        return "\n".join(f"- {n}" for n in self.notes)
