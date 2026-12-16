from __future__ import annotations

import time

import pytest

from nrag import rules, to_query
from nrag.rules import is_ack, needs_history

UNIT = "สวัสดีครับ รบกวนสอบถาม **ค่าธรรมเนียม** <b>card</b> `code` 😅 how much? thanks! "

PATHOLOGICAL = {
    "mixed": UNIT * (100_000 // len(UNIT)),
    "letter_run": "a" * 5000 + " " + "ก" * 5000 + " word " * 15_000,
    "star_run": "*" * 5000 + " text " * 15_000,
    "unclosed_bold": "**a " * 25_000,  # many openers, no valid closer
    "unclosed_strike": "~~b " * 25_000,
    "unclosed_tags": "<b " * 33_000,
    "particles": "ได้ไหมครับ " * 9_000,
    "thanks_tail": ". thanks" * 12_000,
    "then_what": "แล้ว" + "ก" * 50_000 + "ล",
    "laughter": "5" * 100_000 + " ขำมาก",  # as an earlier turn: one run of 5s, split many ways
    "ok_thanks": "ok thanks " * 10_000 + "x",  # as an earlier turn: "ok thanks" or "ok" + "thanks"
    "k_laughter": "kkkkk kkkkkkk " * 4_000 + "x",  # as an earlier turn: each run read whole
    # quoted or inline-code text next to particles: each particle is checked against the quotes
    "quoted_particles": '"x" ครับ ' * 11_111,
    "code_particles": "`x` ครับ " * 11_111,
    "quoted_then_particle": "'a' ครับ " * 8_000,
    "quoted_replies": "[" + ", ".join(['"ได้ค่ะ"', '"ขอบคุณค่ะ"', '"เรียบร้อยครับ"'] * 2_000) + "]",
    # a run of glued particles with no space or punctuation after it
    "glued_particles": "ครับ" * 25_000 + "x",
    "glued_kha": "คะ" * 25_000 + "x",
    "glued_mixed": "ครับค่ะจ้า" * 6_000 + "ๆ",
    "particle_commas": "กค่ะ," * 30_000,  # each particle is checked for a compared twin
    "particle_bangs": "กคะ!" * 50_000,
    "glued_tildes": "ค่ะ~" * 15_000 + "x" + "~" * 20_000 + "ค่ะ",
    "quoted_glued": '"a" ' * 12_000 + "ครับก" * 10_000,
    # patterns the inputs above never reach
    "about_words": "how do you say สวัสดีครับ in English อะไรครับ? thanks! " * 1_800,
    "emoticons": "^_^ ^^ hello ^ " * 6_000,
    "dear": "dear " + "sir " * 25_000,
    "dear_comma": "dear sir, " * 5_000,  # _EN_DEAR matches (the "dear" input never does)
    "closed_strike": "~~ab~~ " * 8_000,  # _EMPHASIS's strike branch matches every pair
    "q_tail": "แปลว่าอะไรครับ "
    * 3_500,  # _Q_TAIL is tried at each question word and matches the last
    "coordinated_particles": "ค่ะ กับ คะ หรือ ครับ and ค่ะ " * 2_500,
    "thai_thanks": "ราคา ขอบคุณครับ " * 6_000,
    "en_thanks_in_thai": "ราคาครับ thanks ครับ " * 3_000 + " " * 20_000 + "x",
    "unclosed_far": ("**" + "word " * 59 + " ") * 335,  # each opener scans its full 300-char span
    "size_like": "aaaa " + "xX" * 25_000 + " " + "ไซส์x" * 10_000,  # every x could start a size
    "lead_separators": "Hi, "
    + "!-" * 25_000
    + "x",  # after an opener: one glued run, read back to front
}


@pytest.mark.parametrize("name", sorted(PATHOLOGICAL))
def test_long_input_linear(name):
    text = PATHOLOGICAL[name]
    assert len(text) >= 50_000
    t0 = time.perf_counter()
    out = to_query(text, history=["previous question about fees"])
    assert time.perf_counter() - t0 < 0.5, name
    assert out


FOLLOW_UP = "ราคาล่ะ"  # short and ends in ล่ะ: rule 5 always reads the earlier turn
# Rule 5 runs is_ack on the whole cleaned earlier turn, before cutting it to 200 characters.
HISTORY_TURNS = {
    "laughter": "5" * 1_000 + " ขำมาก",
    "laughter_bursts": "5555555555 " * 90 + "ตลกมาก",
    "ok_thanks": "ok thanks " * 100 + "x",
    "ok_emoticons": "ok^^ thanks^_^ " * 70
    + "x",  # rule 2 keeps ^^ glued to ASCII; is_ack reads past it
    "thanks_for": "Thanks for the update on ticket 4821, " * 30
    + "x",  # is_ack peels a kept thanks-for clause
}


@pytest.mark.parametrize("name", sorted(HISTORY_TURNS))
def test_earlier_turn_is_fast(name):
    assert needs_history(FOLLOW_UP)
    t0 = time.perf_counter()
    out = to_query(FOLLOW_UP, history=[HISTORY_TURNS[name]])
    assert time.perf_counter() - t0 < 0.05, name
    assert out.endswith(" " + FOLLOW_UP)  # the earlier turn was read and carried


@pytest.mark.parametrize("name", sorted(PATHOLOGICAL))
def test_long_earlier_turn_linear(name):
    assert needs_history(FOLLOW_UP)
    t0 = time.perf_counter()
    out = to_query(FOLLOW_UP, history=[PATHOLOGICAL[name]])
    assert time.perf_counter() - t0 < 0.5, name
    assert out.endswith(FOLLOW_UP)


def test_every_ack_phrase_reads_one_way():
    """A phrase that also reads as two ("ok thanks" = "ok" + "thanks") doubles is_ack's work per repeat."""
    words = rules._ACK_WORDS  # what rules._ACK_ONLY reads
    for a in words:
        for b in words:
            for sep in ("", " "):
                t0 = time.perf_counter()
                is_ack((a + sep + b + " ") * 18 + "x")
                assert time.perf_counter() - t0 < 0.05, (a, b)


def test_big_glossary_stays_linear():
    """A glossary of thousands of keys must not make each message try every key."""
    import random
    import string

    from nrag import Cleaner

    rng = random.Random(0)
    g = {
        "".join(rng.choice(string.ascii_uppercase) for _ in range(rng.randint(2, 5))): "latin"
        for _ in range(2000)
    }
    g.update(
        {
            "".join(
                rng.choice("กขคงจฉชซดตถทนบปผพฟมยรลวสหอ") for _ in range(rng.randint(2, 4))
            ): "ไทย"
            for _ in range(1000)
        }
    )
    g["SLA"] = "service level agreement"
    c = Cleaner(g)
    text = UNIT * (100_000 // len(UNIT)) + " what is our sla?"
    t0 = time.perf_counter()
    out = c(text)
    assert time.perf_counter() - t0 < 0.5
    assert out.endswith("sla (service level agreement)?")


@pytest.mark.parametrize("key,full", [("ID", "identifier"), ("a", "b c"), ("กทม", "กรุงเทพมหานคร")])
def test_glossary_many_hits_linear(key, full):
    """Each hit checks whether its full form is already in the message: once per form, not per hit."""
    from nrag import Cleaner

    text = (key + " ") * (100_000 // (len(key) + 1))
    t0 = time.perf_counter()
    out = Cleaner({key: full})(text)
    assert time.perf_counter() - t0 < 0.5
    assert out.count(f"{key} ({full})") == text.count(key)
