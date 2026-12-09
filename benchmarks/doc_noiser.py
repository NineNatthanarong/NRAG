"""Real-world mess for benchmark documents: what scraped web pages, CMS exports and copy-paste
leave in a corpus (HTML wrappers and entities, markdown, invisible characters, fullwidth
forms, CRLF and space runs, navigation and cookie boilerplate).

Its patterns come from that list, not from ``nrag``'s rules or word lists (spec §7): only the
function names in ``rules.py`` were looked up, to wire ``--doc-proc``. An independent check
found no copied list (``about``, ``all``, ``our``, ``your`` in the boilerplate are also in
``lexicon.py``). So a document-side run measures whether the library's normalisation
generalizes, not whether it undoes its own patterns. Seeded by the caller's
``random.Random``; no other randomness.
"""

from __future__ import annotations

import random
import re
import unicodedata

LEVELS = ("light", "heavy")

# per document: html, md (markdown), boiler, crlf, ws (space runs); the rest per word or gap
RATES = {
    "light": {"html": .3, "md": .3, "boiler": .2, "crlf": .3, "ws": .3,
              "nbsp": .02, "zw": .015, "wide": .01, "emph": .02},
    "heavy": {"html": 1.0, "md": 1.0, "boiler": 1.0, "crlf": 1.0, "ws": 1.0,
              "nbsp": .08, "zw": .08, "wide": .05, "emph": .05},
}
# invisible characters seen in scraped text: mostly ZWSP (Thai word-break hints), some ZWNJ,
# ZWJ, word joiner, soft hyphen and a stray byte-order mark
INVISIBLE = ("​",) * 5 + ("‌", "‍", "⁠", "­", "﻿")
BOILERPLATE = {
    "en": ("Home | About | Products | Contact | Login",
           "We use cookies to improve your experience. By continuing you accept our "
           "Cookie Policy. [Accept all]",
           "Skip to main content",
           "Share this: Facebook · Twitter · LinkedIn · Email",
           "© 2025 Example Media. All rights reserved. Privacy & Terms"),
    "th": ("หน้าแรก | เกี่ยวกับเรา | บริการ | ติดต่อเรา | เข้าสู่ระบบ",
           "เว็บไซต์นี้ใช้คุกกี้เพื่อมอบประสบการณ์ที่ดีที่สุด [ยอมรับทั้งหมด]",
           "ข้ามไปยังเนื้อหาหลัก",
           "แชร์: Facebook · LINE · X",
           "สงวนลิขสิทธิ์ © 2568 นโยบายความเป็นส่วนตัว & ข้อกำหนด"),
}
LINK_TEXT = {"en": ("Read more", "Source", "Click here"), "th": ("อ่านต่อ", "ที่มา", "คลิกที่นี่")}
EMPHASIS = ("**{}**", "__{}__", "*{}*", "_{}_")
BULLETS = ("- ", "* ", "• ", "1. ")
_THAI = re.compile("[฀-๿]")
_SENTENCE_END = re.compile(r"[.!?]$")


def _wide(word: str) -> str:
    """ASCII letters, digits and symbols -> their fullwidth forms (U+FF01..U+FF5E)."""
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in word)


def _invisible(word: str, rng: random.Random) -> str:
    """Invisible characters inside the word, never in front of a combining mark."""
    spots = [i for i in range(1, len(word)) if not unicodedata.category(word[i]).startswith("M")]
    if not spots:
        return word
    for i in sorted(rng.sample(spots, min(len(spots), 1 + len(word) // 25)), reverse=True):
        word = word[:i] + rng.choice(INVISIBLE) + word[i:]
    return word


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")


def noise_doc(title: str, text: str, level: str, rng: random.Random) -> str:
    """``title`` + ``text`` as a messy source document at ``level`` ("light"|"heavy")."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    r = RATES[level]
    on = {k: rng.random() < r[k] for k in ("html", "md", "boiler", "crlf", "ws")}
    lang = "th" if _THAI.search(title + text) else "en"
    nl = "\r\n" if on["crlf"] else "\n"

    lines: list[list[str]] = [[]]
    for word in text.split():
        if rng.random() < r["wide"]:
            word = _wide(word)
        if rng.random() < r["zw"]:
            word = _invisible(word, rng)
        if on["md"] and rng.random() < r["emph"]:
            word = rng.choice(EMPHASIS).format(word)
        if on["html"]:
            word = _escape(word)
        lines[-1].append(word)
        # paragraph breaks at sentence ends (and, rarely, mid-flow as in pasted PDFs)
        if on["crlf"] and rng.random() < (.6 if _SENTENCE_END.search(word) else .02):
            lines.append([])

    def gap() -> str:
        x = rng.random()
        if x < r["nbsp"]:
            return "&nbsp;" if on["html"] and rng.random() < .5 else "\u00a0"
        if on["ws"] and x < r["nbsp"] + .1:
            return rng.choice(("  ", "   ", " \t "))
        return " "

    body = []
    for i, words in enumerate(w for w in lines if w):
        line = words[0] + "".join(gap() + w for w in words[1:])
        if on["md"] and i and rng.random() < .3:
            line = rng.choice(BULLETS) + line
        body.append(line)

    if on["html"]:
        head = f"<h1>{_escape(title)}</h1>" if title else ""
        sep = rng.choice(("</p>" + nl + "<p>", "<br>" + nl, "<br><br>"))
        url = f"https://www.example.com/{rng.choice(('news', 'blog', 'kb'))}/{rng.randrange(10**6)}"
        link = f'<a href="{url}">{rng.choice(LINK_TEXT[lang])}</a>'
        out = (f'<div class="content">{nl}{head}{nl}<p>{sep.join(body)}</p>{nl}'
               f"<p>{link}</p><br>{nl}</div>")
    else:
        head = (rng.choice(("# ", "## ", "### ")) + title) if title and on["md"] else title
        out = nl.join(([head] if head else []) + body) if on["crlf"] or on["md"] else \
            " ".join(([head] if head else []) + body)
    if on["boiler"]:
        line = rng.choice(BOILERPLATE[lang])
        out = line + nl + out if rng.random() < .5 else out + nl + line
    if on["ws"]:
        out = rng.choice(("", " ", "\t")) + out + rng.choice(("", "  ", nl))
    return out
