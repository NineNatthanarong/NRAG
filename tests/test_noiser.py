from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from noiser import TEMPLATES, noise

EN = [
    "how do refunds work",
    "what is the annual fee for the gold card",
    "reset password on mobile app",
    "does vitamin d reduce covid mortality",
    "API rate limit per minute",
]
TH = [
    "ค่าธรรมเนียมรายปีบัตรเครดิต",
    "วิธีขอคืนเงิน",
    "ลืมรหัสผ่านแอปทำยังไง",
    "ดอกเบี้ยเงินกู้กยศ",
    "สมัครประกันสังคมมาตรา 40",
]


def _pairs(n):
    for i in range(n):
        lang, qs = ("en", EN) if i % 2 == 0 else ("th", TH)
        yield i, lang, qs[i % len(qs)]


def test_deterministic():
    for i, lang, q in _pairs(50):
        for level in ("light", "medium", "heavy"):
            a = noise(q, level, lang, random.Random(i))
            b = noise(q, level, lang, random.Random(i))
            assert a == b


def test_light_changes_about_half():
    changed = 0
    for i in range(1000):
        q = EN[i % len(EN)]
        out = noise(q, "light", "en", random.Random(i))
        assert q in out
        changed += out != q
    assert 400 <= changed <= 600


def test_medium_changes_every_query():
    for i, lang, q in _pairs(500):
        assert noise(q, "medium", lang, random.Random(i)) != q


def test_heavy_adds_emoji_and_both_ends():
    for i, lang, q in _pairs(200):
        out = noise(q, "heavy", lang, random.Random(i))
        assert len(out) > len(q)
        assert any(e in out for e in TEMPLATES[lang]["emoji"])


def test_templates_shape():
    for lang in ("th", "en"):
        assert len(TEMPLATES[lang]["greeting"]) >= 10
        assert len(TEMPLATES[lang]["trailing"]) >= 10
        assert TEMPLATES[lang]["emoji"]


@pytest.mark.parametrize("level,lang", [("extreme", "en"), ("medium", "jp")])
def test_bad_level_raises(level, lang):
    with pytest.raises(ValueError):
        noise("q", level, lang, random.Random(0))


def test_elongation_never_lands_inside_ids():
    """People stretch expressive words ("sooo"), not IDs, versions or URLs."""
    q = "covid-19 brca1 mir-21 v2.10 a@b.co snake_case 10:30 api"
    for seed in range(200):
        out = noise(q, "heavy", "en", random.Random(seed))
        for tok in ("covid-19", "brca1", "mir-21", "v2.10", "a@b.co", "snake_case", "10:30"):
            assert tok in out, (seed, out)
