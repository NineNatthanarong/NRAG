"""The cleaning rules. Each is a pure ``str -> str`` built from module-level regexes.

Rule order (see :class:`nrag.cleaner.Cleaner`): normalize -> strip_markup -> strip_filler
-> empty fallback -> glossary -> history. Spec: docs/superpowers/specs/2026-12-09-nrag-clean-design.md §5.
"""

from __future__ import annotations

import re
import unicodedata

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
