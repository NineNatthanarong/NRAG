from __future__ import annotations

import sys
from pathlib import Path

import pytest

from nrag import Cleaner, clean
from nrag import lexicon as lex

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


@pytest.mark.parametrize("bad", [{"": "x"}, {"  ": "x"}, {"k": ""}, {1: "x"}, {"k": None}])
def test_bad_glossary_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        Cleaner(bad)


def test_noiser_overlap_under_half():
    """At most half the benchmark's noise templates may appear verbatim in the cleaner's lists.

    Keeps the benchmark measuring generalization, not the cleaner undoing its own noiser.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from noiser import TEMPLATES

    def norm(s):
        return s.strip(" ,!?").lower()

    pairs = {
        ("en", "greeting"): lex.EN_GREETINGS + lex.EN_PREAMBLES,
        ("en", "trailing"): lex.EN_THANKS,
        ("th", "greeting"): lex.TH_GREETINGS + lex.TH_PREAMBLES,
        ("th", "trailing"): lex.TH_THANKS + lex.TH_PARTICLES,
    }
    for (lang, kind), words in pairs.items():
        known = {norm(w) for w in words}
        templates = [norm(t) for t in TEMPLATES[lang][kind]]
        share = sum(t in known for t in templates) / len(templates)
        assert share <= 0.5, (lang, kind, share)
