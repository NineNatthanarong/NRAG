"""doc_noiser: messy real-world documents, seeded, independent of the cleaner."""

from __future__ import annotations

import random
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import doc_noiser
from doc_noiser import noise_doc

EN = ("Vitamin D and immunity",
      " ".join(f"Sentence {i} says that vitamin D levels & outcomes were measured in 2019 cohorts."
               for i in range(40)))
TH = ("ประกันสังคม",
      " ".join(f"ผู้ประกันตนมาตรา {i} ได้รับสิทธิประโยชน์ทดแทนกรณีเจ็บป่วยและคลอดบุตร" for i in range(40)))
ZW = "[​‌‍⁠­﻿]"


def heavy(doc, seed=0):
    return noise_doc(*doc, "heavy", random.Random(seed))


def test_it_is_seeded_and_checks_its_level():
    assert heavy(EN, 1) == heavy(EN, 1) and heavy(EN, 1) != heavy(EN, 2)
    with pytest.raises(ValueError):
        noise_doc(*EN, "medium", random.Random(0))


@pytest.mark.parametrize("seed", range(5))
def test_heavy_has_every_kind_of_mess(seed):
    out = heavy(EN, seed)
    for mark in ("<div", "<p>", "<br>", "&nbsp;", "&amp;", '<a href="', "**", "\r\n", "\u00a0"):
        assert mark in out, mark
    assert re.search(r"(^|>)(- |\* |• |1\. )", out, re.M)            # markdown bullets
    assert re.search(f"[A-Za-z]{ZW}+[A-Za-z]", out)          # inside a Latin word
    assert re.search("[\uff10-\uff5a]", out)                  # fullwidth digits or letters
    assert re.search("[^ \u00a0] {2,}[^ ]", out)               # a run of spaces
    assert any(line in out for b in doc_noiser.BOILERPLATE.values() for line in b)


@pytest.mark.parametrize("seed", range(5))
def test_thai_words_get_zero_width_characters_and_thai_boilerplate(seed):
    out = heavy(TH, seed)
    assert re.search(f"[฀-๿]{ZW}+[฀-๿]", out)
    assert any(line in out for line in doc_noiser.BOILERPLATE["th"])


def _kept(out, text):
    """Share of the text's words still there verbatim, counted with multiplicity."""
    have, want = Counter(out.split()), Counter(text.split())
    return sum(min(have[w], n) for w, n in want.items()) / sum(want.values())


def test_light_is_lighter_than_heavy_but_not_a_no_op():
    docs = [(f"Title {i}", EN[1]) for i in range(30)]
    light = [noise_doc(*d, "light", random.Random(i)) for i, d in enumerate(docs)]
    hard = [heavy(d, i) for i, d in enumerate(docs)]
    assert sum(out != f"{t} {x}" for out, (t, x) in zip(light, docs, strict=True)) >= 20
    kept_light = sum(_kept(o, d[1]) for o, d in zip(light, docs, strict=True)) / len(docs)
    kept_heavy = sum(_kept(o, d[1]) for o, d in zip(hard, docs, strict=True)) / len(docs)
    assert kept_light > 0.9 and kept_heavy < kept_light - 0.1
    assert any(re.search(r"^#{1,3} Title", o, re.M) for o in light)     # a markdown heading


def test_a_doc_without_title_or_text_still_works():
    assert isinstance(noise_doc("", "", "heavy", random.Random(0)), str)
    assert isinstance(noise_doc("", "word", "light", random.Random(0)), str)


def test_the_noiser_is_written_without_the_cleaner():
    src = Path(doc_noiser.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+nrag\b", src, re.M)
