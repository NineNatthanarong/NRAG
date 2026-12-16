from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from heldout_check import _present, score


def test_present_compares_after_rule_1_and_without_code_backticks():
    assert _present("๑,๒๙๐ บาท", "ราคา 1,290 บาท")  # Thai digits fold on both sides
    assert _present("`df.mean()`", "why does df.mean() fail")  # spec drops the backticks
    assert not _present("```", "def f(): pass")  # empty after folding: never "present"
    assert not _present("\U0001f512", "what does the icon mean")  # a lost emoji is still lost


def test_score_counts_keep_and_drop():
    rows = [
        {
            "id": "x",
            "message": "Hi! how do refunds work? thanks",
            "core": "how do refunds work?",
            "must_keep": ["refunds"],
            "must_drop": ["Hi!"],
        }
    ]
    s = score(rows)
    assert (s["keep"], s["drop"], s["core"]) == (1.0, 1.0, 1.0)
