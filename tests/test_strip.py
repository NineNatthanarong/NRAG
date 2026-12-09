from __future__ import annotations

import pytest

from nrag import clean
from nrag.rules import strip_filler, strip_markup


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("**refund** policy", "refund policy"),
        ("# Title", "Title"),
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


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("`pip install nrag` fails", "pip install nrag fails"),
        # Quoted or code text is mentioned, not used: its filler is the subject (spec: keep
        # the contents of inline code as they are).
        ('อยากให้แชทบอทตอบลงท้ายด้วย "ครับ" แทน "ค่ะ" ต้องตั้งค่าตรงไหน',
         'อยากให้แชทบอทตอบลงท้ายด้วย "ครับ" แทน "ค่ะ" ต้องตั้งค่าตรงไหน'),
        ('ตั้งข้อความตอบกลับว่า "สวัสดีค่ะ ยินดีต้อนรับ" ใน LINE OA ยังไงคะ',
         'ตั้งข้อความตอบกลับว่า "สวัสดีค่ะ ยินดีต้อนรับ" ใน LINE OA ยังไง'),
        ("พูดว่า 'สวัสดีครับ' เป็นภาษาญี่ปุ่นยังไง", "พูดว่า 'สวัสดีครับ' เป็นภาษาญี่ปุ่นยังไง"),
        ("ร้าน \u201cครับผม คาเฟ่\u201d สาขาอารีย์ เปิดกี่โมงคะ",
         'ร้าน "ครับผม คาเฟ่" สาขาอารีย์ เปิดกี่โมง'),   # curly quotes fold to ASCII
        ('"สวัสดีครับ" แปลว่าอะไร', '"สวัสดีครับ" แปลว่าอะไร'),
        ("regex `(ครับ|ค่ะ|คะ)$` ลบคำว่า คะแนน ด้วย ทำไงครับ",
         "regex (ครับ|ค่ะ|คะ)$ ลบคำว่า คะแนน ด้วย ทำไง"),
        # apostrophes are not quotes; filler outside the quotes still goes
        ("what's the difference between 'hi' and 'hey' ครับ",
         "what's the difference between 'hi' and 'hey'"),
        ("it's the users' fee ครับ", "it's the users' fee"),
    ],
)
def test_quoted_and_code_text_keeps_its_filler(raw, expected):
    assert clean(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        # an emoji named by the word next to it is the subject of the question
        ("What does the \U0001f512 icon next to my card mean?",
         "What does the \U0001f512 icon next to my card mean?"),
        ("what does the \U0001f64f emoji mean when Thai people text it?",
         "what does the \U0001f64f emoji mean when Thai people text it?"),
        ("อีโมจิ \U0001f64f แปลว่าอะไร", "อีโมจิ \U0001f64f แปลว่าอะไร"),
        ("the \U0001f44d reaction on my post", "the \U0001f44d reaction on my post"),
        # decoration still goes, even when the message talks about icons elsewhere
        ("Hi \U0001f44b how do I change my app icon?", "Hi how do I change my app icon?"),
        ("what does this error mean? \U0001f62d", "what does this error mean?"),
        ("great\U0001f44dthanks", "great thanks"),
    ],
)
def test_emoji_named_as_the_subject_is_kept(raw, expected):
    assert clean(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("what does # mean in python", "what does # mean in python"),
        ("เครื่องหมาย # ใน Python ใช้ทำอะไร", "เครื่องหมาย # ใน Python ใช้ทำอะไร"),
        ("## Problem my app crashes", "Problem my app crashes"),
        ("should I use <br> or <br />", "should I use <br> or <br />"),       # tags as the subject
        ("why does the tokenizer add <s> at the start and </s> at the end",
         "why does the tokenizer add <s> at the start and </s> at the end"),
        ("why is 2**31-1 the max int and not 2**32", "why is 2**31-1 the max int and not 2**32"),
        ("exclude **/node_modules/** in tsconfig", "exclude **/node_modules/** in tsconfig"),
        ("def f(self, **kwargs): super().f(**kwargs)", "def f(self, **kwargs): super().f(**kwargs)"),
        ("⌘⇧P doesn't open the palette", "⌘⇧P doesn't open the palette"),
        ("how to escape a ` in markdown", "how to escape a ` in markdown"),
        ("**Note:** refunds take 5 days", "Note: refunds take 5 days"),
        ("⌚ watch band size", "watch band size"),
    ],
)
def test_markup_rule_leaves_subjects_alone(raw, expected):
    assert clean(raw) == expected
