from __future__ import annotations

import pytest

from nrag import clean
from nrag.rules import strip_filler, strip_markup


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("**refund** policy", "refund policy"),
        ("# Title", "Title"),
        ("`pip install nrag` fails", "pip install nrag fails"),
        ("<b>hi</b> there", "hi there"),
        ("ราคา 😅🙏", "ราคา"),
        ("great👍thanks", "great thanks"),
        ("<br/>hello<br />world", "hello world"),
        ("<p>Hello <b>team</b></p>", "Hello team"),
    ],
)
def test_strip_markup(raw, expected):
    assert strip_markup(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "https://a.com/x?y=1 ไม่เข้า",
        "if a < b and c > d",
        "__init__ error",
        "C# error",
        "F# vs C#",
        "#refund policy",
        "2**10 overflow",
        "vector<int> error",
        "Map<A, B> type",
        "price © 2024 ®",
        "what does <br> do",          # tag names asked about, not markup
        "<div> vs <span>",
        "how to center a <div>",
        "how do I close </div> properly",
    ],
)
def test_strip_markup_leaves_alone(text):
    assert strip_markup(text) == text


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("สวัสดีครับ รบกวนสอบถามหน่อยค่ะ ค่าธรรมเนียมเท่าไหร่คะ", "ค่าธรรมเนียมเท่าไหร่"),
        ("Hello, how do refunds work? Thanks!", "how do refunds work?"),
        ("ได้ไหมครับ แล้วถ้าไม่มีบัตรล่ะคะ", "ได้ไหม แล้วถ้าไม่มีบัตรล่ะ"),
        ("ขอ API key ใหม่ยังไงครับ", "ขอ API key ใหม่ยังไง"),
        ("can you tell me how to reset my password", "how to reset my password"),
        ("Hi there! I have a question: what is the annual fee?", "what is the annual fee?"),
        ("ราคาเท่าไหร่ ขอบคุณครับ", "ราคาเท่าไหร่"),
        ("สวัสดีค่ะ🙏 ส่งของกี่วันคะ", "ส่งของกี่วัน"),
        ("ได้ไหม ครับ", "ได้ไหม"),
        ("ได้ไหมครับ?", "ได้ไหม?"),
        ("ได้ไหมนะคะ", "ได้ไหมนะ"),
        ("เปิดบัญชีได้ไหมครับครับ", "เปิดบัญชีได้ไหม"),
    ],
)
def test_clean_chat(raw, expected):
    assert clean(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "คะแนนสอบออกเมื่อไหร่",
        "ทีมไหนชนะ",
        "ใครเป็นเจ้า",
        "hello world program in python",
        "Hilton hotel price",
        "how to write a thank you",
        "วิธีเขียนคำขอบคุณ",
        "สวัสดีปีใหม่ภาษาอังกฤษ",
        "Hi John, how do refunds work?",   # greeting + name: kept, conservative
        "can you tell me apart from my twin",
        "ทรงคุณค่า",                      # ends in ค่า, which is a word here
    ],
)
def test_hazards_unchanged(text):
    assert clean(text) == text


def test_particle_after_word_ending_in_na_keeps_the_word():
    # stripping a compound นะคะ would eat the นะ of ชนะ
    assert clean("ทีมไหนชนะคะ") == "ทีมไหนชนะ"


def test_all_filler_not_empty():
    assert clean("สวัสดีครับ") == "สวัสดีครับ"
    assert clean("thanks!") == "thanks!"
    assert clean("🙏") == "🙏"
    assert clean("Hi!") == "Hi!"


def test_strip_filler_is_idempotent():
    q = "สวัสดีครับ รบกวนสอบถามหน่อยค่ะ ค่าธรรมเนียมเท่าไหร่คะ"
    once = strip_filler(q)
    assert strip_filler(once) == once
