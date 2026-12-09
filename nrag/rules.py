"""The cleaning rules. Each is a pure ``str -> str`` built from module-level regexes.

Rule order (see :class:`nrag.cleaner.Cleaner`): normalize -> strip_markup -> strip_filler
-> empty fallback -> glossary -> history. Spec: docs/superpowers/specs/2026-12-09-nrag-clean-design.md §5.
"""

from __future__ import annotations

import re
import unicodedata

from . import lexicon as lex

# ---------------------------------------------------------------- rule 1: normalize

# Zero-width, bidi, BOM, soft hyphen, tag and other invisible format/control characters.
# Whitespace controls (\t \n \r \x0b \x0c \x1c-\x1f) are kept here and collapsed later.
_INVISIBLE = re.compile(
    "[\x00-\x08\x0e-\x1b\x7f-\x9f\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e"
    "\u2060-\u2064\u2066-\u206f\ufeff\ufff9-\ufffb\U000e0000-\U000e007f]"
)
_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
# An identical Thai above/below vowel or tone mark typed twice in a row.
_DUP_THAI_MARK = re.compile("([\u0e31\u0e34-\u0e3a\u0e47-\u0e4e])\\1+")
# NFKC splits sara am (ำ) into nikhahit + sara aa; put it back, tone mark first.
_SPLIT_SARA_AM = re.compile("\u0e4d([\u0e48-\u0e4b]?)\u0e32")
# Thai consonants, following/leading vowels and mai yamok, repeated 3+ times.
_THAI_RUN = re.compile("([\u0e01-\u0e2e\u0e30\u0e32\u0e33\u0e40-\u0e46])\\1{2,}")
_LATIN_RUN = re.compile(r"([a-z])\1{2,}")
_ANY_RUN = re.compile("([a-z\u0e01-\u0e2e\u0e30\u0e32\u0e33\u0e40-\u0e46])\\1\\1")
# A token with any of these is an ID, URL, path, email, time or identifier: no Latin collapse.
_PROTECTED_TOKEN = re.compile(r"[0-9./@_:]")
_TOKEN = re.compile(r"\S+")
_SPACES = re.compile(r"\s+")


def _collapse_token(m: re.Match) -> str:
    tok = _THAI_RUN.sub(r"\1", m.group(0))
    # Short tokens (xxxl, aaa, www, iii) are kept: their triples are usually real.
    if len(tok) > 4 and not _PROTECTED_TOKEN.search(tok):
        tok = _LATIN_RUN.sub(r"\1\1", tok)
    return tok


def normalize(text: str) -> str:
    """Rule 1: Unicode/Thai normalization, elongation collapse and whitespace cleanup."""
    s = unicodedata.normalize("NFKC", text)
    s = _INVISIBLE.sub("", s)
    s = s.translate(_THAI_DIGITS)
    s = _DUP_THAI_MARK.sub(r"\1", s)
    s = _SPLIT_SARA_AM.sub("\\1\u0e33", s)
    if _ANY_RUN.search(s):
        s = _TOKEN.sub(_collapse_token, s)
    return _SPACES.sub(" ", s).strip()


# ---------------------------------------------------------------- rule 2: strip markup

_HTML_TAG = re.compile(
    r"</?(?:a|abbr|b|blockquote|br|code|del|div|em|font|h[1-6]|hr|i|img|ins|kbd|li|mark|ol|p"
    r"|pre|q|s|small|span|strong|sub|sup|table|tbody|td|th|thead|tr|u|ul)(?:\s[^<>]*)?/?>",
    re.IGNORECASE,
)
_EMPHASIS = re.compile(r"(\*\*|~~)(?=\S)(.+?)(?<=\S)\1")  # **x** and ~~x~~, not 2**10
_HEADING = re.compile(r"(?:^|(?<=\s))#{1,6}(?=\s)")         # "# Title", not C# or #tag
_EMOJI = re.compile(
    "[\U0001f000-\U0001faff\u2600-\u27bf\u2b00-\u2bff\u2300-\u23ff"
    "\ufe0e\ufe0f\u20e3\u3030\u303d\u3297\u3299]+"
)


def strip_markup(text: str) -> str:
    """Rule 2: drop emoji, HTML tags, **bold**/~~strike~~ markers, backticks, # headings.

    URLs, underscores and the text inside backticks are kept.
    """
    s = _HTML_TAG.sub(" ", text)
    s = _EMPHASIS.sub(r"\2", s)
    s = s.replace("`", "")
    s = _HEADING.sub(" ", s)
    s = _EMOJI.sub(" ", s)
    return _SPACES.sub(" ", s).strip()


# ---------------------------------------------------------------- rule 3: strip chat filler


def _alt(words) -> str:
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


# A particle glued to the next Thai letter is only safe for ครับ / ค่ะ: คะ starts คะแนน and
# จ้า starts จ้าง, so those need a non-Thai character (or the end) after them.
_TH_PART = (
    f"(?:(?:{_alt(('ครับผม', 'ครับ', 'ค่ะ'))})"
    f"|(?:{_alt(set(lex.TH_PARTICLES) - {'ครับผม', 'ครับ', 'ค่ะ'})})(?=$|[^\u0e00-\u0e7f]))"
)
_EN_GREETING = re.compile(
    rf"^(?:{_alt(lex.EN_GREETINGS)})(?:\s+(?:{_alt(lex.EN_GREETING_TAILS)}))?\s*(?:[,!.:;]+|$)",
    re.IGNORECASE,
)
_EN_PREAMBLE = re.compile(
    rf"^(?:(?:{_alt(p for p in lex.EN_PREAMBLES if p.endswith(':'))})"
    rf"|(?:{_alt(p for p in lex.EN_PREAMBLES if not p.endswith(':'))})"
    rf"(?=\s+(?:{_alt(lex.EN_PREAMBLE_NEXT)})\b))",
    re.IGNORECASE,
)
_TH_GREETING = re.compile(rf"^(?:{_alt(lex.TH_GREETINGS)})(?:{_TH_PART}|(?=\s|$))")
_TH_PREAMBLE = re.compile(
    rf"^(?:{_alt(lex.TH_PREAMBLES)})(?:{_alt(lex.TH_SOFTENERS)})*{_TH_PART}?")
_LEADING = (_EN_GREETING, _EN_PREAMBLE, _TH_GREETING, _TH_PREAMBLE)

_EN_THANKS = re.compile(rf"([.!?])\s*(?:{_alt(lex.EN_THANKS)})[\s.!]*$", re.IGNORECASE)
_TH_THANKS = re.compile(rf"\s(?:{_alt(lex.TH_THANKS)})(?:นะ)?(?:{_alt(lex.TH_PARTICLES)})?[\s.!]*$")
# Particles at the end of a clause; never right after a leading vowel (เจ้า is a word).
_TH_PARTICLE_END = re.compile(
    rf"(?<![\u0e40-\u0e44])(?:{_alt(lex.TH_PARTICLES)})+(?=$|[\s,.!?;:)\]\"'])")


def strip_filler(text: str) -> str:
    """Rule 3: greetings and preambles at the start, thanks at the end, Thai particles."""
    s = text
    for _ in range(4):  # "Hi! Quick question: ..." peels in rounds
        new = s
        for rx in _LEADING:
            new = rx.sub("", new, count=1)
        if new == s:
            break
        s = new.lstrip(" ,.!:;-")
    s = _EN_THANKS.sub(r"\1", s)
    s = _TH_THANKS.sub("", s)
    s = _TH_PARTICLE_END.sub("", s)
    return _SPACES.sub(" ", s).strip()
