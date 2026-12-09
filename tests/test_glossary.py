from __future__ import annotations

import sys
from pathlib import Path

import pytest

from nrag import Cleaner, clean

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


def test_longest_first():
    g = {"สปส": "สำนักงานประกันสังคม", "สปสช": "สำนักงานหลักประกันสุขภาพแห่งชาติ"}
    assert Cleaner(g)("สปสช คุ้มครองอะไร") == "สปสช (สำนักงานหลักประกันสุขภาพแห่งชาติ) คุ้มครองอะไร"


def test_no_double_expand():
    text = "กยศ (กองทุนเงินให้กู้ยืมเพื่อการศึกษา) กู้ได้กี่บาท"
    assert Cleaner(KYS)(text) == text
    assert Cleaner(SLA)("sla vs service level agreement") == "sla vs service level agreement"


def test_every_occurrence_expanded():
    assert Cleaner(SLA)("SLA or sla") == "SLA (service level agreement) or sla (service level agreement)"


def test_clean_kwarg_matches_cleaner():
    for t in ("กยศ กู้ได้กี่บาทครับ", "what is our sla?", "nothing to expand"):
        g = {**KYS, **SLA}
        assert clean(t, glossary=g) == Cleaner(g)(t)


def test_empty_glossary_is_identity():
    assert Cleaner({})("what is our sla?") == clean("what is our sla?")


@pytest.mark.parametrize("bad", [{"": "x"}, {"  ": "x"}, {"k": ""}, {1: "x"}, {"k": None},
                                 {"x" * 201: "too long"}])
def test_bad_glossary_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        Cleaner(bad)


@pytest.mark.parametrize("bad", [[("SLA", "service level agreement")], "SLA", 0, ""])
def test_non_mapping_glossary_rejected(bad):
    with pytest.raises(TypeError, match="glossary must be a mapping"):
        Cleaner(bad)
    with pytest.raises(TypeError, match="glossary must be a mapping"):
        clean("what is our sla?", glossary=bad)


def test_any_mapping_is_a_glossary():
    from collections import OrderedDict
    from types import MappingProxyType

    for g in (OrderedDict(SLA), MappingProxyType(SLA)):
        assert Cleaner(g)("what is our sla?") == "what is our sla (service level agreement)?"
    assert clean("what is our sla?", glossary={}) == "what is our sla?"


@pytest.mark.parametrize("glossary,text", [
    ({"API": "application programming interface"}, "AP\u0130 nedir?"),
    ({"API": "application programming interface"}, "ap\u0131 key nerede?"),
    ({"MI": "myocardial infarction"}, "normal m\u0131?"),
    ({"k\u0131sa": "short"}, "KISA yol"),
])
def test_turkish_dotted_i_is_left_alone(glossary, text):
    """re's IGNORECASE matches Turkish dotted/dotless I to i, casefold() does not: no crash."""
    assert Cleaner(glossary)(text) == clean(text)


def test_turkish_dotted_i_in_history():
    c = Cleaner({"API": "application programming interface"})
    assert c("what about it?", history=["AP\u0130 nedir?"]) == "AP\u0130 nedir? what about it?"


def test_noiser_overlap_under_half():
    """At most half of the benchmark's noise templates may be ones clean() removes entirely.

    Keeps the benchmark measuring generalization, not the cleaner undoing its own noiser
    (spec §7). Judged by behaviour, not string equality: " ขอบคุณครับ" counts as known
    because the thanks rule removes it, though no list holds that exact string.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from noiser import TEMPLATES

    query = {"en": "how do refunds work?", "th": "ค่าธรรมเนียมเท่าไหร่"}
    for lang, kinds in TEMPLATES.items():
        q = query[lang]
        for kind in ("greeting", "trailing"):
            temps = kinds[kind]
            removed = [t for t in temps if clean(t + q if kind == "greeting" else q + t) == clean(q)]
            assert len(removed) / len(temps) <= 0.5, (lang, kind, removed)
