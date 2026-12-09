from __future__ import annotations

import pytest

from nrag import Cleaner, clean
from nrag.rules import needs_history


def test_thai_reference():
    out = Cleaner()("แล้วอันนั้นล่ะครับ", history=["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมครับ"])
    assert out == "บัตรเครดิตมีค่าธรรมเนียมรายปีไหม แล้วอันนั้นล่ะ"


def test_english_reference():
    out = clean("what about the pro plan?", history=["How much is the basic plan?"])
    assert out == "How much is the basic plan? what about the pro plan?"


def test_self_contained_untouched():
    q = "How do I reset my password on the mobile app"
    assert clean(q, history=["What are your opening hours?"]) == q


@pytest.mark.parametrize("history", [None, [], ()])
def test_no_history_no_carry(history):
    assert clean("what about the pro plan?", history=history) == "what about the pro plan?"


def test_only_last_turn():
    out = clean("and for students?", history=["Do you ship to Japan?", "How much is the premium plan?"])
    assert out == "How much is the premium plan? and for students?"


def test_it_does_not_trigger():
    q = "Is it possible to export data to CSV from the dashboard"
    assert clean(q, history=["How much is the premium plan?"]) == q


def test_previous_turn_is_cleaned_too():
    out = clean("ตัวนี้ราคาเท่าไหร่คะ", history=["สวัสดีค่ะ มีบัตรเดบิตแบบไหนบ้างคะ 🙏"])
    assert out == "มีบัตรเดบิตแบบไหนบ้าง ตัวนี้ราคาเท่าไหร่"


def test_empty_previous_turn_adds_nothing():
    assert clean("what about the pro plan?", history=["   "]) == "what about the pro plan?"


def test_glossary_applies_to_both_turns():
    c = Cleaner({"SLA": "service level agreement"})
    assert c("and the SLA?", history=["What is the uptime of the pro plan?"]) == (
        "What is the uptime of the pro plan? and the SLA (service level agreement)?")


@pytest.mark.parametrize("bad", ["a single string", b"bytes", 42, [None]])
def test_bad_history_rejected(bad):
    with pytest.raises(TypeError):
        clean("what about it?", history=bad)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("แล้วอันนั้นล่ะ", True),
        ("ตัวนี้ราคาเท่าไหร่", True),
        ("แล้วถ้าเป็นนักศึกษาหละ", True),
        ("ราคา", True),                       # short Thai
        ("refund policy?", True),             # 2 tokens
        ("what about the pro plan?", True),
        ("And for students?", True),
        ("how about weekends", True),
        ("this one is cheaper right", True),
        ("บัตรเครดิตมีค่าธรรมเนียมรายปีไหม", False),
        ("How do I reset my password on the mobile app", False),
        ("Is it possible to export data to CSV from the dashboard", False),
        ("Android app crashes when I open settings", False),
    ],
)
def test_needs_history(text, expected):
    assert needs_history(text) is expected
