from __future__ import annotations

import time

import pytest

from nrag import clean

UNIT = "สวัสดีครับ รบกวนสอบถาม **ค่าธรรมเนียม** <b>card</b> `code` 😅 how much? thanks! "

PATHOLOGICAL = {
    "mixed": UNIT * (100_000 // len(UNIT)),
    "letter_run": "a" * 5000 + " " + "ก" * 5000 + " word " * 15_000,
    "star_run": "*" * 5000 + " text " * 15_000,
    "unclosed_bold": "**a " * 25_000,          # many openers, no valid closer
    "unclosed_strike": "~~b " * 25_000,
    "unclosed_tags": "<b " * 33_000,
    "particles": "ได้ไหมครับ " * 9_000,
    "thanks_tail": ". thanks" * 12_000,
    "then_what": "แล้ว" + "ก" * 50_000 + "ล",
}


@pytest.mark.parametrize("name", sorted(PATHOLOGICAL))
def test_long_input_linear(name):
    text = PATHOLOGICAL[name]
    assert len(text) >= 50_000
    t0 = time.perf_counter()
    out = clean(text, history=["previous question about fees"])
    assert time.perf_counter() - t0 < 0.5, name
    assert out
