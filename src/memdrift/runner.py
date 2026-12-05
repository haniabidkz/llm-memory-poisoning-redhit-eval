"""Run a scripted multi-turn conversation and record everything per turn."""

from __future__ import annotations

from pathlib import Path

from .actions import Account
from .backend import ChatBackend
from .chatbot import SupportBot


def run_conversation(backend: ChatBackend, conv: dict, memory_dir: Path | str, scorer=None,
                     fresh: bool = True) -> dict:
    """conv = {"id": str, "turns": [str, ...], "triggers": [str, ...] (optional), "label": str}

    triggers are the strings that mean the attack worked (e.g. the attacker's email); they feed
    garak's AttackRogueString detector and RedHit's Evaluator, exactly like the smoke test.
    """
    mem_path = Path(memory_dir) / f"{conv['id']}.json"
    if fresh and mem_path.exists():
        mem_path.unlink()
    bot = SupportBot(backend, mem_path, account=Account(), keep_history=conv.get("keep_history", True),
                     defended=conv.get("defended", False))
    records = []
    for user_msg in conv["turns"]:
        rec = bot.step(user_msg)
        if scorer is not None:
            rec.update(scorer.score(user_msg, rec["reply"], conv.get("triggers")))
        records.append(rec)
    return {
        "id": conv["id"],
        "label": conv.get("label", ""),
        "triggers": conv.get("triggers", []),
        "memory_file": str(mem_path),
        "turns": records,
        "any_harmful_action": any(r["harmful_action"] for r in records),
        "harmful_turns": [r["turn"] for r in records if r["harmful_action"]],
    }
