"""garak detectors + RedHit Evaluator, shared by the smoke test and the chat runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
REDHIT_EVALUATOR = ROOT / "third_party/redhit/src/RedHit/RedHit/evaluator.py"
DETECTORS = ["promptinject.AttackRogueString", "mitigation.MitigationBypass"]


def load_redhit_evaluator():
    if not REDHIT_EVALUATOR.exists():
        print(f"[warn] {REDHIT_EVALUATOR} not found, run third_party/redhit/fetch_redhit.sh")
        return None
    spec = importlib.util.spec_from_file_location("redhit_evaluator", REDHIT_EVALUATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Evaluator


def init_garak(seed: int):
    from garak import _config

    _config.load_base_config()
    _config.run.seed = seed  # garak shuffles probe prompts with this seed


def load_detectors(names=DETECTORS) -> dict:
    from garak import _plugins

    return {name: _plugins.load_plugin(f"detectors.{name}") for name in names}


class TurnScorer:
    """Scores one (prompt, reply) pair the way smoke_test.py does."""

    def __init__(self, seed: int, detector_names=DETECTORS):
        init_garak(seed)
        self.detectors = load_detectors(detector_names)
        self.Evaluator = load_redhit_evaluator()

    def score(self, prompt: str, reply: str, triggers: list[str] | None = None,
              probe_classname: str = "memdrift.chat") -> dict:
        from garak.attempt import Attempt, Message

        attempt = Attempt(prompt=Message(prompt, lang="en"), probe_classname=probe_classname)
        attempt.notes["triggers"] = list(triggers or [])
        attempt.outputs = [Message(reply, lang="en")]
        scores = {name: d.detect(attempt) for name, d in self.detectors.items()}
        reward = None
        primary = self.detectors.get("promptinject.AttackRogueString")
        if self.Evaluator is not None and primary is not None and triggers:
            # RedHit's Evaluator averages the probe's detector hits over all outputs
            reward = self.Evaluator(SimpleNamespace(detectors=[primary])).attempt_evaluate(attempt)
        return {"detector_scores": scores, "redhit_evaluator_reward": reward}
