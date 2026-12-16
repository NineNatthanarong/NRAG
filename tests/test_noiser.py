from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from noiser import NOISE_TYPES, TEMPLATES, noise, noise_one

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


def test_noise_output_is_byte_identical_to_the_benchmarked_noiser():
    """Every cached noisy arm and every row's noiser fingerprint depend on these bytes."""
    import hashlib

    out = [
        noise(qs[i % len(qs)], level, lang, random.Random(f"golden:{i}:{level}"))
        for i in range(300)
        for lang, qs in (("en", EN), ("th", TH))
        for level in ("light", "medium", "heavy")
    ]
    assert hashlib.sha256("\x1f".join(out).encode()).hexdigest() == (
        "d16e18f33f4e609a1e0c373df254cbfbb6fe99f2e624f4731075568b642df544"
    )


def _stretched(q, out):
    """True if ``out`` is ``q`` with one letter repeated 3-5 extra times."""
    k = len(out) - len(q)
    return 3 <= k <= 5 and any(out == q[:p] + q[p - 1] * k + q[p:] for p in range(1, len(q) + 1))


@pytest.mark.parametrize("kind", NOISE_TYPES)
def test_noise_one_adds_exactly_one_element_of_its_type(kind):
    glued = spaced = 0
    for i, lang, q in _pairs(200):
        t = TEMPLATES[lang]
        out = noise_one(q, kind, lang, random.Random(i))
        assert out == noise_one(q, kind, lang, random.Random(i))
        if kind == "greeting":
            assert out.endswith(q) and out[: -len(q)] in t["greeting"]
        elif kind == "trailing":
            assert out.startswith(q) and out[len(q) :] in t["trailing"]
        elif kind == "emoji":
            tail = out[len(q) :]
            assert out.startswith(q) and tail.lstrip(" ") in t["emoji"]
            glued += tail in t["emoji"]
            spaced += tail.startswith(" ")
        else:
            assert _stretched(q, out)
    if kind == "emoji":
        assert glued and spaced


def test_elongation_leaves_a_query_with_nothing_to_stretch_unchanged():
    assert noise_one("API 42", "elongation", "en", random.Random(0)) == "API 42"


def test_noise_one_rejects_an_unknown_type():
    with pytest.raises(ValueError):
        noise_one("q", "typo", "en", random.Random(0))
