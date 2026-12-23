from __future__ import annotations

import sys
from pathlib import Path

import pytest

from nrag import Cleaner, to_query

KYS = {"กยศ": "กองทุนเงินให้กู้ยืมเพื่อการศึกษา"}
SLA = {"SLA": "service level agreement"}


def test_thai_append():
    assert Cleaner(KYS)("กยศ กู้ได้กี่บาทครับ") == "กยศ (กองทุนเงินให้กู้ยืมเพื่อการศึกษา) กู้ได้กี่บาท"


def test_thai_glued_to_next_word():
    assert Cleaner(KYS)("กยศกู้ได้กี่บาท") == "กยศ (กองทุนเงินให้กู้ยืมเพื่อการศึกษา)กู้ได้กี่บาท"


def test_latin_whole_token():
    c = Cleaner(SLA)
    assert c("what is our sla?") == "what is our sla (service level agreement)?"
    assert c("SLAs per region") == "SLAs per region"
    assert c("ISLAND resort") == "ISLAND resort"


IDS = {
    "API": "application programming interface",
    "COVID": "coronavirus disease",
    "ERR": "error",
    "CI": "continuous integration",
    "ID": "identifier",
    **SLA,
}


@pytest.mark.parametrize(
    "text",
    [
        "https://api.example.com/v2/users returns 500",
        "ERR-0001 on login",
        "is COVID-19 vaccine free",
        "how do I mock `api.get()` in pytest",
        "email support@sla.example.com",
        "bug in ./api/v2/handler.py",
        "open sla.pdf",
        "ci.yml fails on main",
        "ID-1234 not found",
    ],
)
def test_latin_key_inside_a_longer_token_is_left_alone(text):
    """URLs, paths, e-mails, file names and hyphenated IDs stay contiguous (spec: whole tokens)."""
    assert Cleaner(IDS)(text) == to_query(text)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("(SLA) terms", "(SLA (service level agreement)) terms"),
        ('"SLA" meaning', '"SLA (service level agreement)" meaning'),
        ("SLA, OLA", "SLA (service level agreement), OLA"),
        ("API: how do I get a key", "API (application programming interface): how do I get a key"),
        ("ข้อตกลง(SLA)คืออะไร", "ข้อตกลง(SLA (service level agreement))คืออะไร"),
        ("ใช้API ยังไง", "ใช้API (application programming interface) ยังไง"),
    ],
)
def test_latin_key_between_brackets_or_before_punctuation(text, expected):
    assert Cleaner(IDS)(text) == expected


NAVY = {"ทร": "กองทัพเรือ"}
POLICE = {"ตร": "สำนักงานตำรวจแห่งชาติ"}
FDA = {"อย": "สำนักงานคณะกรรมการอาหารและยา", "อย.": "สำนักงานคณะกรรมการอาหารและยา"}


@pytest.mark.parametrize(
    "glossary,text",
    [
        (NAVY, "ไม่ทราบรหัสผ่าน"),
        (POLICE, "บัตรประชาชนหาย"),
        (FDA, "อาหารเสริมตัวไหนอร่อย ขอแบบน้อยน้ำตาลหน่อย"),
        (FDA, "ที่อยู่จัดส่งเปลี่ยนได้ไหม"),
        (FDA, "ขอดูหน่อย. ได้ไหม"),
        ({"ม.": "มหาวิทยาลัย"}, "ม.ค. ปีหน้า"),  # inside another dotted abbreviation
        ({"ม.6": "มัธยมศึกษาปีที่ 6"}, "ม.6เรียนกี่วิชา"),  # glued: a miss, not a split
        ({"ต.": "ตำบล"}, "ต.ค. นี้ส่งของได้ไหม"),
        ({"อ.": "อำเภอ"}, "ผอ.โรงเรียนชื่ออะไร"),
    ],
)
def test_short_thai_key_never_splits_a_word(glossary, text):
    """A key of 1-2 Thai characters is everywhere inside longer words: it must stand alone."""
    assert Cleaner(glossary)(text) == to_query(text)


@pytest.mark.parametrize(
    "glossary,text,expected",
    [
        (POLICE, "บัตรหาย ต้องไปแจ้ง ตร ไหม", "บัตรหาย ต้องไปแจ้ง ตร (สำนักงานตำรวจแห่งชาติ) ไหม"),
        (FDA, "มี อย. ไหม", "มี อย. (สำนักงานคณะกรรมการอาหารและยา) ไหม"),
        ({"ม.6": "มัธยมศึกษาปีที่ 6"}, "ม.6 เรียนกี่วิชา", "ม.6 (มัธยมศึกษาปีที่ 6) เรียนกี่วิชา"),
        (
            {"สป": "สำนักงานปลัด", "สปส": "สำนักงานประกันสังคม"},
            "สปส กับ สป ต่างกันไหม ไปสปาได้ไหม",
            "สปส (สำนักงานประกันสังคม) กับ สป (สำนักงานปลัด) ต่างกันไหม ไปสปาได้ไหม",
        ),
        (
            KYS,
            "สมัครกยศได้ถึงวันไหน",
            "สมัครกยศ (กองทุนเงินให้กู้ยืมเพื่อการศึกษา)ได้ถึงวันไหน",
        ),  # 3+ letters: glued is fine
        # a dotted key may touch the name after it (จ.เชียงใหม่), just not another dotted letter (ม.ค.)
        ({"จ.": "จังหวัด"}, "จ.เชียงใหม่ ส่งกี่วัน", "จ. (จังหวัด)เชียงใหม่ ส่งกี่วัน"),
        ({"รพ.": "โรงพยาบาล"}, "รพ.ศิริราช เปิดกี่โมง", "รพ. (โรงพยาบาล)ศิริราช เปิดกี่โมง"),
        ({"ชม.": "ชั่วโมง"}, "จอดรถชม.ละเท่าไหร่", "จอดรถชม.ละเท่าไหร่"),  # glued on the left: left alone
        ({"ชม.": "ชั่วโมง"}, "จอดรถ ชม.ละเท่าไหร่", "จอดรถ ชม. (ชั่วโมง)ละเท่าไหร่"),
    ],
)
def test_short_thai_key_standing_alone_expands(glossary, text, expected):
    assert Cleaner(glossary)(text) == expected


def test_longest_first():
    g = {"สปส": "สำนักงานประกันสังคม", "สปสช": "สำนักงานหลักประกันสุขภาพแห่งชาติ"}
    assert Cleaner(g)("สปสช คุ้มครองอะไร") == "สปสช (สำนักงานหลักประกันสุขภาพแห่งชาติ) คุ้มครองอะไร"


def test_no_double_expand():
    text = "กยศ (กองทุนเงินให้กู้ยืมเพื่อการศึกษา) กู้ได้กี่บาท"
    assert Cleaner(KYS)(text) == text
    assert Cleaner(SLA)("sla vs service level agreement") == "sla vs service level agreement"


def test_every_occurrence_expanded():
    assert (
        Cleaner(SLA)("SLA or sla")
        == "SLA (service level agreement) or sla (service level agreement)"
    )


def test_clean_kwarg_matches_cleaner():
    for t in ("กยศ กู้ได้กี่บาทครับ", "what is our sla?", "nothing to expand"):
        g = {**KYS, **SLA}
        assert to_query(t, glossary=g) == Cleaner(g)(t)


def test_empty_glossary_is_identity():
    assert Cleaner({})("what is our sla?") == to_query("what is our sla?")


@pytest.mark.parametrize(
    "bad",
    [
        {"": "x"},
        {"  ": "x"},
        {"k": ""},
        {1: "x"},
        {"k": None},
        {"x" * 201: "too long"},
        {"\ufdfa" * 12: "216 after NFKC"},
    ],
)
def test_bad_glossary_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        Cleaner(bad)


@pytest.mark.parametrize("bad", [[("SLA", "service level agreement")], "SLA", 0, ""])
def test_non_mapping_glossary_rejected(bad):
    with pytest.raises(TypeError, match="glossary must be a mapping"):
        Cleaner(bad)
    with pytest.raises(TypeError, match="glossary must be a mapping"):
        to_query("what is our sla?", glossary=bad)


def test_any_mapping_is_a_glossary():
    from collections import OrderedDict
    from types import MappingProxyType

    for g in (OrderedDict(SLA), MappingProxyType(SLA)):
        assert Cleaner(g)("what is our sla?") == "what is our sla (service level agreement)?"
    assert to_query("what is our sla?", glossary={}) == "what is our sla?"


@pytest.mark.parametrize(
    "glossary,text",
    [
        ({"API": "application programming interface"}, "AP\u0130 nedir?"),
        ({"API": "application programming interface"}, "ap\u0131 key nerede?"),
        ({"MI": "myocardial infarction"}, "normal m\u0131?"),
        ({"k\u0131sa": "short"}, "KISA yol"),
    ],
)
def test_turkish_dotted_i_is_left_alone(glossary, text):
    """re's IGNORECASE matches Turkish dotted/dotless I to i, casefold() does not: no crash."""
    assert Cleaner(glossary)(text) == to_query(text)


def test_turkish_dotted_i_in_history():
    c = Cleaner({"API": "application programming interface"})
    assert c("what about it?", history=["AP\u0130 nedir?"]) == "AP\u0130 nedir? what about it?"


@pytest.mark.parametrize(
    "glossary,text,expected",
    [
        (
            {"COVID\u201319": "coronavirus disease 2019"},
            "COVID\u201319 vaccine",
            "COVID-19 (coronavirus disease 2019) vaccine",
        ),  # en dash folded to "-" in both
        ({"iPhone\u2122": "Apple phone"}, "iPhone\u2122 price", "iPhone (Apple phone) price"),
        (
            {"Wi\u2011Fi": "wireless network"},
            "Wi\u2011Fi password",
            "Wi-Fi (wireless network) password",
        ),
        (
            {"\u0e21.\u0e56": "มัธยมศึกษาปีที่ 6"},
            "\u0e21.\u0e56 เรียนกี่วิชา",
            "ม.6 (มัธยมศึกษาปีที่ 6) เรียนกี่วิชา",
        ),
        (
            {"\u0e19\u0e49\u0e4d\u0e32ประปา": "การประปา"},
            "\u0e19\u0e49\u0e4d\u0e32ประปา ไม่ไหล",
            "น้ำประปา (การประปา) ไม่ไหล",
        ),  # sara am typed as two marks
    ],
)
def test_keys_are_normalized_like_the_text(glossary, text, expected):
    assert Cleaner(glossary)(text) == expected


def test_full_form_is_normalized_like_the_text():
    text = "ม.6 คือ มัธยมศึกษาปีที่ \u0e56 ใช่ไหม"  # already written out, with a Thai digit
    assert Cleaner({"ม.6": "มัธยมศึกษาปีที่ \u0e56"})(text) == to_query(text)


def test_key_that_normalizes_to_nothing_rejected():
    with pytest.raises(ValueError):
        Cleaner({"\u2122": "trademark"})


TITLES = {
    "Hello I Love You": "song by The Doors",
    "Good Morning, Vietnam": "1987 film",
    "HI": "Hawaii",
    **SLA,
}


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hello I Love You lyrics", "Hello I Love You (song by The Doors) lyrics"),
        ("Good Morning, Vietnam cast", "Good Morning, Vietnam (1987 film) cast"),
        ("Hello I Love You lyrics. Thanks!", "Hello I Love You (song by The Doors) lyrics."),
        ("Hi, how much is shipping?", "how much is shipping?"),  # a key no longer than the greeting
        ("Hello, what is our SLA?", "what is our SLA (service level agreement)?"),
    ],
)
def test_a_key_that_runs_past_a_greeting_keeps_it(text, expected):
    """The remedy for titles that open like chat."""
    assert Cleaner(TITLES)(text) == expected


def test_a_title_key_survives_in_the_carried_turn():
    out = Cleaner(TITLES)("what about the bass line?", history=["Hello I Love You lyrics"])
    assert out == "Hello I Love You (song by The Doors) lyrics what about the bass line?"


def test_the_carry_cut_never_shortens_a_key_into_another():
    """An unspaced earlier turn is cut at 200 characters; cut through สปสช, it would read สปส."""
    g = {"สปส": "สำนักงานประกันสังคม", "สปสช": "สำนักงานหลักประกันสุขภาพแห่งชาติ"}
    body = "รายละเอียดเพิ่มเติมเกี่ยวกับสิทธิการรักษาพยาบาลของผู้ประกันตนและครอบครัว" * 5
    turn = body[:197] + "สปสชคุ้มครองไหม" + "เพิ่มเติมอีกนิด" * 5
    assert to_query(turn) == turn
    assert Cleaner(g)("แล้วอันนั้นล่ะ", history=[turn]) == body[:197] + " แล้วอันนั้นล่ะ"


@pytest.mark.parametrize(
    "glossary,turn",
    [
        ({"HMM": "hidden Markov model"}, "HMM"),
        ({"Sure Thing": "Duke Ellington album"}, "Sure Thing"),
        ({"Gotcha": "1985 film"}, "Gotcha"),
        ({"ตกลง": "ข้อตกลงการค้า"}, "ตกลง"),
    ],
)
def test_a_glossary_term_turn_is_not_an_ack(glossary, turn):
    """A turn that is only a listed term ("HMM") says something, though it reads like "hmm"."""
    out = Cleaner(glossary)(
        "is there a python library for it?", history=["How do I reset my router password?", turn]
    )
    assert out == (
        f"How do I reset my router password? {turn} ({glossary[turn]}) "
        "is there a python library for it?"
    )


def test_noiser_overlap_under_half():
    """At most half of the benchmark's noise templates may be ones to_query() removes entirely.

    Keeps the benchmark measuring generalization, not the cleaner undoing its own noiser.
    Judged by behaviour, not string equality: " ขอบคุณครับ" counts as known
    because the thanks rule removes it, though no list holds that exact string.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from noiser import TEMPLATES

    query = {"en": "how do refunds work?", "th": "ค่าธรรมเนียมเท่าไหร่"}
    for lang, kinds in TEMPLATES.items():
        q = query[lang]
        for kind in ("greeting", "trailing"):
            temps = kinds[kind]
            removed = [
                t for t in temps if to_query(t + q if kind == "greeting" else q + t) == to_query(q)
            ]
            assert len(removed) / len(temps) <= 0.5, (lang, kind, removed)


EVERYDAY = {
    "IT": "information technology",
    "US": "United States",
    "OR": "operating room",
    "WHO": "World Health Organization",
}


@pytest.mark.parametrize(
    "text",
    [
        "can you fix it",
        "tell us more",
        "red or blue",
        "who wrote this",
        "It is broken",
        "it support",
    ],
)
def test_a_key_that_is_an_everyday_word_leaves_the_word_alone(text):
    assert Cleaner(EVERYDAY)(text) == text


@pytest.mark.parametrize(
    "glossary,text,expected",
    [
        (EVERYDAY, "IT support", "IT (information technology) support"),
        (EVERYDAY, "can IT fix it", "can IT (information technology) fix it"),
        (EVERYDAY, "ฝ่าย it อยู่ไหน", "ฝ่าย it (information technology) อยู่ไหน"),
        # typed in lower case in the glossary: the owner asked for it
        ({"it": "information technology"}, "it support", "it (information technology) support"),
        # not a grammar word: people do type these in lower case
        ({"PIN": "personal code"}, "reset my pin", "reset my pin (personal code)"),
    ],
)
def test_an_everyday_word_key_still_expands(glossary, text, expected):
    assert Cleaner(glossary)(text) == expected
