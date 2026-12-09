"""Chat-style noise for benchmark queries.

Written independently of ``nrag``'s cleaning rules and word lists, so a benchmark built on
it measures whether the cleaner generalizes to chat noise, not whether it undoes its own
templates. Levels follow the design spec (docs/superpowers/specs/2026-12-09-nrag-clean-design.md §7).
"""

from __future__ import annotations

import random

TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        "greeting": (
            "Hi, ", "Hello! ", "hey ", "Hi there, ", "Good morning, ", "hello team, ",
            "Hey guys ", "Sorry to bother you, ", "Quick q: ", "Hi admin, ", "Excuse me, ",
            "yo ",
        ),
        "trailing": (
            " thx", " pls help", "??", " thanks!", " thank you so much", " please", "!!",
            " asap", " any help appreciated", " cheers", " ty",
        ),
        "emoji": ("🙏", "😅", "😊", "👍", "🤔", "😭", "✨", "❤️"),
    },
    "th": {
        "greeting": (
            "สวัสดีครับ ", "สวัสดีค่ะ ", "แอดมินคะ ", "พี่ครับ ขอถามหน่อย ", "รบกวนหน่อยค่ะ ",
            "ขอโทษนะคะ ", "หวัดดีครับ ", "เรียนเจ้าหน้าที่ ", "ฮัลโหล ", "คือว่า ",
            "แอดคะ อยากทราบว่า ", "สอบถามหน่อยครับ ",
        ),
        "trailing": (
            "ครับ", "ค่ะ", "คะ", "นะคะ", "คับ", " ขอบคุณมากค่ะ", " ขอบคุณครับ", "ค้าบ",
            "อ่ะ", "คร้าบ", "ค่า", " รบกวนด้วยนะคะ", "งับ",
        ),
        "emoji": ("🙏", "😅", "😊", "👍", "🤔", "😭", "✨", "❤️"),
    },
}

LEVELS = ("light", "medium", "heavy")


def _stretchable(ch: str) -> bool:
    return "a" <= ch <= "z" or "ก" <= ch <= "ฮ"  # Latin lowercase, Thai consonants


def _elongate(text: str, rng: random.Random) -> str:
    """Repeat one letter 3-5 extra times inside a word of 3+ letters ("sooooo", "มากกกก")."""
    words = text.split(" ")
    spots = [(wi, ci) for wi, w in enumerate(words) if sum(c.isalpha() for c in w) >= 3
             for ci, c in enumerate(w) if _stretchable(c)]
    if not spots:
        return text
    wi, ci = rng.choice(spots)
    w = words[wi]
    words[wi] = w[:ci + 1] + w[ci] * rng.randint(3, 5) + w[ci + 1:]
    return " ".join(words)


def noise(query: str, level: str, lang: str, rng: random.Random) -> str:
    """Return ``query`` wrapped in chat noise at ``level`` ("light"|"medium"|"heavy")."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    if lang not in TEMPLATES:
        raise ValueError(f"lang must be one of {tuple(TEMPLATES)}, got {lang!r}")
    t = TEMPLATES[lang]

    if level == "light":
        if rng.random() >= 0.5:
            return query
        if rng.random() < 0.5:
            return rng.choice(t["greeting"]) + query
        return query + rng.choice(t["trailing"])

    if level == "heavy":
        greet = trail = emoji = True
        stretches = 2
    else:  # medium: independent draws
        greet = rng.random() < 0.6
        trail = rng.random() < 0.7
        emoji = rng.random() < 0.3
        stretches = int(rng.random() < 0.3)

    out = query
    for _ in range(stretches):
        out = _elongate(out, rng)
    if greet:
        out = rng.choice(t["greeting"]) + out
    if trail:
        out = out + rng.choice(t["trailing"])
    if emoji:
        out = out + rng.choice(("", " ")) + rng.choice(t["emoji"])
    if out == query:  # nothing drawn (or nothing stretchable): every medium query gets noise
        out = rng.choice(t["greeting"]) + query
    return out


NOISE_TYPES = ("greeting", "trailing", "emoji", "elongation")


def noise_one(query: str, kind: str, lang: str, rng: random.Random) -> str:
    """``query`` with exactly one noise element of ``kind``, drawn as ``noise`` draws it (E2:
    one noise type at a time). An emoji is glued or spaced at random. Elongation leaves a
    query with no stretchable word unchanged, so its arm can change fewer than all queries."""
    if kind not in NOISE_TYPES:
        raise ValueError(f"kind must be one of {NOISE_TYPES}, got {kind!r}")
    if lang not in TEMPLATES:
        raise ValueError(f"lang must be one of {tuple(TEMPLATES)}, got {lang!r}")
    t = TEMPLATES[lang]
    if kind == "greeting":
        return rng.choice(t["greeting"]) + query
    if kind == "trailing":
        return query + rng.choice(t["trailing"])
    if kind == "emoji":
        return query + rng.choice(("", " ")) + rng.choice(t["emoji"])
    return _elongate(query, rng)
