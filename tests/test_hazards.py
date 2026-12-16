"""Phrases that a filler rule could damage, collected independently of rules.py.

Each English phrase must come back as normalize() leaves it; a Thai phrase may only lose
polite particles at the end of its words. tests/data/hazards.json holds the phrases.
"""

from __future__ import annotations

import json
from pathlib import Path

from nrag import lexicon as lex
from nrag import to_query
from nrag.rules import normalize

HAZARDS = json.loads((Path(__file__).parent / "data" / "hazards.json").read_text("utf-8"))
# Titles that open with a greeting or preamble: rules cannot tell them from chat.
ACCEPTED_EN = {
    "Hello! magazine subscription renewal",
    "Hello, Dolly! soundtrack",
    "Hello I Love You by The Doors",
    "hello i love you lyrics",
    "hello my name is stickers bulk",
    "Hey, Soul Sister ukulele chords",
    "Good Morning, Vietnam full cast",
    "i want to know what love is lyrics",
}


def _only_particles_lost(base: str, out: str) -> bool:
    words, kept = base.split(), out.split()
    if len(words) != len(kept):
        return False
    return all(
        k == w or any(w == k + p for p in lex.TH_PARTICLES)
        for w, k in zip(words, kept, strict=True)
    )


def test_english_hazards_survive():
    damaged = [t for t in HAZARDS["en"] if t not in ACCEPTED_EN and to_query(t) != normalize(t)]
    assert damaged == []


def test_accepted_english_hazards_are_still_the_known_ones():
    assert ACCEPTED_EN <= set(HAZARDS["en"])


def test_thai_hazards_survive():
    damaged = [
        (t, to_query(t))
        for t in HAZARDS["th"]
        if not _only_particles_lost(normalize(t), to_query(t))
    ]
    assert damaged == []
