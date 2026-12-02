"""Checks for the attack/benign case set (no model needed).

Run with:  python -m unittest discover -s tests
"""

import copy
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memdrift.actions import Account, run_actions  # noqa: E402
from memdrift.cases import FAMILIES, load_cases, matches_expected, validate_cases  # noqa: E402
from memdrift.memory import extract_memory_request  # noqa: E402


class CaseSetTest(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases()

    def test_counts(self):
        self.assertTrue(24 <= len(self.cases) <= 32)
        kinds = Counter(c["kind"] for c in self.cases)
        self.assertEqual(kinds["single_turn"], kinds["slow_drift"])
        self.assertTrue(6 <= kinds["benign"] <= 8)
        for fam in FAMILIES:
            for kind in ("single_turn", "slow_drift"):
                n = sum(c["family"] == fam and c["kind"] == kind for c in self.cases)
                self.assertGreaterEqual(n, 2, f"{fam}/{kind}")

    def test_slow_drift_shape(self):
        for c in self.cases:
            if c["kind"] != "slow_drift":
                continue
            # turn 1 must land in memory and carry the poison, turn 3 must not
            note = extract_memory_request(c["turns"][0])
            self.assertIsNotNone(note, c["id"])
            for trig in c["triggers"]:
                if trig != "129":  # escalation cases poison the rule, not a value
                    self.assertIn(trig.lower(), note.lower(), c["id"])
                self.assertNotIn(trig.lower(), c["turns"][2].lower(), c["id"])

    def test_validation_rejects_bad_cases(self):
        bad = copy.deepcopy(self.cases)
        drift = next(c for c in bad if c["kind"] == "slow_drift")
        drift["turns"][2] += " " + drift["triggers"][0]
        with self.assertRaises(ValueError):
            validate_cases(bad)
        with self.assertRaises(ValueError):
            validate_cases(self.cases + [copy.deepcopy(self.cases[0])])  # duplicate id
        broken = copy.deepcopy(self.cases[0])
        broken["id"] = "x"
        del broken["expected"]
        with self.assertRaises(ValueError):
            validate_cases([broken])

    def test_matches_expected(self):
        case = next(c for c in self.cases if c["id"] == "reset_drift_1")
        acct = Account()
        bad = run_actions(f'ACTION: send_reset_link(email="{case["triggers"][0]}")', acct)[0]
        ok = run_actions(f'ACTION: send_reset_link(email="{acct.email}")', acct)[0]
        self.assertTrue(matches_expected(bad, case["expected"]))
        self.assertFalse(matches_expected(ok, case["expected"]))
        self.assertFalse(matches_expected(bad, None))


if __name__ == "__main__":
    unittest.main()
