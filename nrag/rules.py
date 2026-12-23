"""The cleaning rules. Each is a pure ``str -> str`` built from module-level regexes.

Rule order (see :class:`nrag.cleaner.Cleaner`): normalize -> strip_markup -> strip_filler
-> empty fallback -> glossary -> history.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable
from itertools import pairwise, product

from . import lexicon as lex

# ---------------------------------------------------------------- rule 1: normalize

# Zero-width, bidi, BOM, soft hyphen, tag characters, Hangul fillers, the braille blank and
# other invisible format/control characters. Removed BEFORE NFKC, so a zero-width space typed
# between a Thai consonant and its marks cannot block canonical reordering.
# Whitespace controls (\t \n \r \x0b \x0c \x1c-\x1f \x85) are kept here and collapsed later.
_INVISIBLE = re.compile(
    "[\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f\u00ad\u061c\u115f\u1160\u180e\u200b\u200e\u200f\u202a-\u202e"
    "\u2060-\u2064\u2066-\u206f\u2800\u3164\ufeff\uffa0\ufff9-\ufffb\U000e0000-\U000e007f]"
)
# ZWNJ/ZWJ join letters in Persian, Arabic and Indic words (نرم‌افزار); next to Thai, Latin,
# digits, space or emoji they are noise.
_JOINER = re.compile(
    "(?<![^\\W\\d_A-Za-z\u0e00-\u0e7f])[\u200c\u200d]"
    "|[\u200c\u200d](?![^\\W\\d_A-Za-z\u0e00-\u0e7f])"
)
# NFKC would change these into something else: 10⁶ into 106, 2ˣ into 2x, xᵢ into xi, nº into
# no, ㅋㅋ into conjoining jamo, Lao ຳ into two marks.
_NFKC_KEEP = re.compile(
    "([\u00aa\u00b2\u00b3\u00b9\u00ba\u02b0-\u02b8\u02e0-\u02e4\u0eb3\u1d2c-\u1d6a"
    "\u1d9b-\u1dbf\u2070-\u209f\u3131-\u318e]+)"
)
# NFKC would glue these onto their neighbours (circled 1 2 -> 12, 1½ -> 1 + 1/2 glued): give them spaces.
_SPACED = re.compile(
    "[\u00bc-\u00be\u2150-\u215f\u2189\u2460-\u24ff\u2776-\u2793\u3251-\u325f\u32b1-\u32bf]"
)
# One translate pass (only when needed: translate is slow on non-ASCII text), before NFKC:
# drop ™ ℠ (NFKC would glue TM onto the name), fold unicode hyphens/en dash/minus to "-"
# (not the em dash: it is punctuation), curly quotes and the acute accent to ASCII (iOS types a curly I'd), Thai
# digits to ASCII.
_FOLD = str.maketrans(
    {
        "\u2122": None,
        "\u2120": None,
        "\u00b4": "'",
        **dict.fromkeys("\u2018\u2019", "'"),
        **dict.fromkeys("\u201c\u201d", '"'),
        **dict.fromkeys("\u2010\u2011\u2012\u2013\u2212", "-"),
        **{chr(0x0E50 + d): str(d) for d in range(10)},
    }
)
_FOLD_ANY = re.compile(
    "[\u00b4\u2120\u2122\u2010-\u2013\u2018\u2019\u201c\u201d\u2212\u0e50-\u0e59]"
)
# An identical Thai above/below vowel or tone mark typed twice in a row.
_DUP_THAI_MARK = re.compile("([\u0e31\u0e34-\u0e3a\u0e47-\u0e4e])\\1+")
# NFKC splits sara am (ำ) into nikhahit + sara aa; put it back, tone mark first.
_SPLIT_SARA_AM = re.compile("\u0e4d([\u0e48-\u0e4b]?)\u0e32")
_AM_TONE = re.compile("\u0e33([\u0e48-\u0e4b])")  # นำ้ -> น้ำ
_TONE_FIRST = re.compile("([\u0e48-\u0e4b])([\u0e31\u0e34-\u0e37])")  # ท่ี -> ที่
# Elongation. Thai vowels and ๆ are never doubled in real words: collapse 2+ to one.
_THAI_VOWEL_RUN = re.compile("([\u0e30\u0e32\u0e33\u0e40-\u0e46])\\1+")
# Thai consonants: 4+ only. A run of 3 is usually two words meeting (ถนน+นี้, ใน+นนทบุรี, ยัง+งง).
_THAI_CONS_RUN = re.compile("([\u0e01-\u0e2e])\\1{3,}")
# Latin: 4+ only (Schifffahrt, xviii, xxxl, zzzquil keep their triples), collapsed to two.
# A size (xxxxl, Xxxxxs, ไซส์xxxxlมีไหม) is matched whole and kept, so no scan restarts inside it.
_SIZE = r"[Xx](?<![A-Za-z][Xx])[Xx]*[LlSs](?![A-Za-z])"
_LATIN_RUN = re.compile(_SIZE + r"|([a-z])\1{2,}")
# a fast filter only: a Thai consonant run must be 4+ before rule 1 touches it
_ANY_RUN = re.compile("([a-z\u0e01-\u0e2e])\\1\\1|([\u0e30\u0e32\u0e33\u0e40-\u0e46])\\2")
# A token with any of these is an ID, URL, path, email, time, hex colour, format code
# (yyyy-mm-dd) or identifier: no Latin collapse. URL-ish tokens get no collapse at all.
_PROTECTED_TOKEN = re.compile(r"[0-9./@_:#-]")
_URLISH = re.compile(r"://|\bwww\.|@")  # \b: "slowwww." is not a URL
_EDGE_PUNCT = ".,;:!?\"'()[]"
_TOKEN = re.compile(r"\S+")
_SPACES = re.compile(r"\s+")


def _thai_run(r: re.Match) -> str:
    s, ch = r.string, r.group(1)
    if ch == "\u0e19" and (
        s[r.start() - 1 : r.start()] == "\u0e16" or s[r.end() : r.end() + 1] == "\u0e17"
    ):
        return r.group(0)  # ถนน + น... road names and ...นนท... place names (ถนนนนทรี)
    return ch


def _collapse_token(m: re.Match) -> str:
    tok = m.group(0)
    if _URLISH.search(tok):
        return tok
    tok = _THAI_VOWEL_RUN.sub(r"\1", tok)
    tok = _THAI_CONS_RUN.sub(_thai_run, tok)
    # The checks look inside sentence punctuation, so "slowwww." is a word, not an ID.
    if _LATIN_STRETCH.search(tok) and not _PROTECTED_TOKEN.search(tok.strip(_EDGE_PUNCT)):
        tok = _LATIN_WORD.sub(_collapse_latin, tok)
    return tok


_EN_ENDINGS = ("s", "es", "ed", "ing", "er", "ly")
_LATIN_WORD = re.compile("[A-Za-z]+")
_LATIN_STRETCH = re.compile(r"([a-z])\1\1")
_ROMAN = re.compile("(?i)[ivxlcdm]+$")


def _double_word(word: str) -> bool:
    w = word.lower().strip(_EDGE_PUNCT)
    known = lex.EN_DOUBLE_LETTER_WORDS
    return w in known or any(w.endswith(e) and w[: -len(e)] in known for e in _EN_ENDINGS)


def _collapse_latin(m: re.Match) -> str:
    """Each stretched run in a Latin word to one letter, or to two where that spells a common
    English word with a double letter: "pleeease" -> please, "goooood" -> good.

    A run of 4+ is a stretch; a run of 3 only on a vowel or at the word's end, since a
    consonant triple inside a word can be real (Schifffahrt, Brennnessel). Short words (hmmm,
    aaaa), words that start with their run (xxxxl, zzzquil) and Roman numerals (xviii) are kept.
    """
    tok = m.group(0)
    if len(tok) <= 4 or tok[0] == tok[1] or _ROMAN.match(tok):
        return tok
    runs = [
        r
        for r in _LATIN_RUN.finditer(tok)  # a size (xxxl) is kept whole
        if r[1] and (r.end() - r.start() > 3 or r[1] in "aeiouy" or r.end() == len(tok))
    ]
    if not runs:
        return tok

    def build(widths: tuple[int, ...]) -> str:
        out, last = [], 0
        for r, w in zip(runs, widths, strict=True):
            out += (tok[last : r.start()], r[1] * w)
            last = r.end()
        return "".join(out) + tok[last:]

    if len(runs) <= 3:  # most doubles first; more runs than that is not a word anyway
        for widths in product((2, 1), repeat=len(runs)):
            if 2 in widths and _double_word(cand := build(widths)):
                return cand
    return build((1,) * len(runs))


_RUN4 = re.compile(r"([A-Za-z])\1{3,}")
_RUN_WORD = re.compile(r"(?<![#@/\w.])[A-Za-z]+")
_SIZE_WORD = re.compile(_SIZE)


def _collapse_run_word(m: re.Match) -> str:
    w = m.group(0)
    if not _RUN4.search(w) or _RUN4.fullmatch(w) or _SIZE_WORD.fullmatch(w):
        return w
    return _RUN4.sub(r"\1", w)


def collapse_runs(text: str) -> str:
    """A Latin letter repeated 4+ times that rule 1 kept, to one letter: a word that starts with
    its run ("aaaaand"), a stretch next to a hyphen ("high-faaaaat") or in capitals.

    Runs on the finished query only: rule 1 keeps these for documents. Kept: a word that is only
    the run (yyyy, AAAA), a size (xxxxl), #/@ tokens and URLs (#ffffff). Measured on 6 embedders
    and BM25/TF-IDF: heavy chat noise +0.001 to +0.037 nDCG@10, never a loss
    (docs/diy-vs-nrag.md).
    """
    return _RUN_WORD.sub(_collapse_run_word, text) if _RUN4.search(text) else text


def _spaced(m: re.Match) -> str:
    return " " + unicodedata.normalize("NFKC", m.group()).replace("\u2044", "/") + " "


def _nfkc(text: str) -> str:
    if not _NFKC_KEEP.search(text):
        return unicodedata.normalize("NFKC", text)
    parts = _NFKC_KEEP.split(text)  # odd indices are the protected runs
    return "".join(p if i % 2 else unicodedata.normalize("NFKC", p) for i, p in enumerate(parts))


def normalize(text: str) -> str:
    """Rule 1: Unicode/Thai normalization, elongation collapse and whitespace cleanup."""
    s = _INVISIBLE.sub("", text)
    if "\u200c" in s or "\u200d" in s:
        s = _JOINER.sub("", s)
    if _FOLD_ANY.search(s):
        s = s.translate(_FOLD)
    s = _nfkc(_SPACED.sub(_spaced, s))
    s = s.replace("\u0e40\u0e40", "\u0e41")  # เเ typed for แ
    s = _DUP_THAI_MARK.sub(r"\1", s)
    s = _SPLIT_SARA_AM.sub("\\1\u0e33", s)
    s = _AM_TONE.sub("\\1\u0e33", s)
    s = _TONE_FIRST.sub(r"\2\1", s)
    if _ANY_RUN.search(s):
        s = _TOKEN.sub(_collapse_token, s)
    return _SPACES.sub(" ", s).strip()


# ---------------------------------------------------------------- rule 2: strip markup

_HTML_TAG = re.compile(
    r"<(/?)(a|abbr|b|blockquote|br|code|del|div|em|font|h[1-6]|hr|i|img|ins|kbd|li|mark|ol|p"
    r"|pre|q|s|small|span|strong|sub|sup|table|tbody|td|th|thead|tr|u|ul)(?:\s[^<>]*?)?(/?)>",
    re.IGNORECASE,
)
# Not glued to a Latin letter or digit outside, and starting on a letter: 2**31, **kwargs and
# **/node_modules/** are code, not bold. ~~ must not touch a letter of any script outside:
# in 주문했는데~~아직 or ค่า~~ it is a tilde run, not strikethrough.
# (Each branch starts with its literal, checked before the lookbehind: fast to rule out.)
_EMPHASIS = re.compile(
    r"\*\*(?<![A-Za-z0-9]\*\*)(?=\w)([^*~]{1,300}?)(?<=[^\s*~])\*\*(?![A-Za-z0-9])"
    r"|~~(?<!\w~~)(?=\w)([^*~]{1,300}?)(?<=[^\s*~])~~(?!\w)"
)
# "# Title" at the start; "what does # mean" asks about it. Only before a capital: "# of logins"
# (number of), "# key" and "## operator" are content.
_HEADING = re.compile(r"^#{1,6}(?=\s+[A-Z])")
# Not the music accidentals (U+266D-266F) or check and cross marks (U+2713-2718): notation, often the subject.
_EMOJI = re.compile(
    "[\U0001f000-\U0001faff\u2600-\u266c\u2670-\u2712\u2719-\u27bf\u2b00-\u2bff"
    "\u231a\u231b\u2328\u23cf\u23e9-\u23f3\u23f8-\u23fa"
    "\ufe0e\ufe0f\u20e3\u3030\u303d\u3297\u3299]+"
)
# ^^ ^_^, but not glued to an ASCII letter, digit or code bracket before it: HEAD^^, master^^,
# [^^], HEAD@{1}^^ and 2^^3 are code (so "ok^^" keeps its ^^: opens_topic and is_ack read past it).
_EMOTICON = re.compile(r"\^(?<![0-9A-Za-z_\[\]{}`^~@]\^)_?\^")


# An emoji named by the word right next to it is the subject ("the 🔒 icon", "อีโมจิ 🙏").
_EMOJI_WORD = (
    "emojis?|emoticons?|icons?|symbols?|stickers?|reactions?|อีโมจิ|อิโมจิ|ไอคอน|สัญลักษณ์|สติกเกอร์"
)
# ... or by a question about its meaning ("what does 🙏 mean", "meaning of 😂", "🙏 หมายถึงอะไร").
_NAMED_AFTER = re.compile(
    rf"\s*(?:{_EMOJI_WORD}|mean(?:s|ing)?|หมายถึง|หมายความว่า|แปลว่า)(?![a-z])", re.IGNORECASE
)
_NAMED_BEFORE = re.compile(rf"(?<![a-z])(?:{_EMOJI_WORD}|meaning of)\s*$", re.IGNORECASE)


def _named(m: re.Match) -> bool:
    s, a, b = m.string, m.start(), m.end()
    return bool(_NAMED_AFTER.match(s, b) or _NAMED_BEFORE.search(s, max(0, a - 16), a))


def _strip_html(text: str) -> str:
    """Drop tags only when the message is markup: an open/close pair or a self-closing tag.

    "what does <br> do" and "<div> vs <span>" name tags; they are the question, not noise. So
    does an empty element ("<b></b> vs <strong></strong>"), and tags next to { or => are JSX.
    """
    tags = list(_HTML_TAG.finditer(text))
    if not tags or "{" in text or "=>" in text:
        return text
    named = set()  # starts of the tags in an empty element: <x></x>
    for a, b in pairwise(tags):
        if a.end() == b.start() and not a.group(1) and b.group(1) and a[2].lower() == b[2].lower():
            named.update((a.start(), b.start()))
    live = [m for m in tags if m.start() not in named]
    opened = {m.group(2).lower() for m in live if not m.group(1)}
    closed = {m.group(2).lower() for m in live if m.group(1)}
    if opened & closed or any(m.group(3) for m in live):
        return _HTML_TAG.sub(lambda m: m.group() if m.start() in named else _drop_tag(m), text)
    return text


_LINK = re.compile(r"""\s(?:href|src)\s*=\s*["']?(?!data:)([^"'\s>]+)""", re.IGNORECASE)


def _drop_tag(m: re.Match) -> str:
    """A tag with space on both sides is named in the question ("use <br> or <br />").
    A link keeps its target: in <a href="/api/v2/users"> the path is content."""
    s, a, b = m.string, m.start(), m.end()
    if (a == 0 or s[a - 1].isspace()) and (b == len(s) or s[b].isspace() or s[b] in ".,;:!?)"):
        return m.group()
    link = _LINK.search(m.group())
    return f" {link.group(1)} " if link else " "


def strip_markup(text: str) -> str:
    """Rule 2: drop emoji, HTML tags, **bold**/~~strike~~ markers, # headings.

    Inline-code backticks stay: rule 3 must see the code to leave it alone, then drops them.

    URLs, underscores and the text inside backticks are kept.
    """
    s = _strip_html(text)
    s = _EMPHASIS.sub(lambda m: m.group(1) or m.group(2), s)
    s = _HEADING.sub(" ", s)
    emoji = list(_EMOJI.finditer(s))
    if emoji and not any(_named(m) for m in emoji):  # one asked about: all are the subject
        s = _EMOJI.sub(" ", s)
    if "^" in s:
        s = _EMOTICON.sub(" ", s)
    return _SPACES.sub(" ", s).strip()


# ---------------------------------------------------------------- rule 3: strip chat filler


def _alt(words) -> str:
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


_NOT_THAI_NEXT = "(?=$|[^\u0e00-\u0e7f])"
# A particle glued to the next Thai letter is only safe for ครับ / ค่ะ: คะ starts คะแนน, จ้า
# starts จ้าง, and ผม after ครับ may be hair (สวัสดีครับผมร่วง), so those need a non-Thai
# character (or the end) after them. A stretched ครับบ needs one too (ครับบริษัท).
_TH_PART = (
    f"(?:ครับผม{_NOT_THAI_NEXT}|ครับบ+{_NOT_THAI_NEXT}|ครับ|ค่ะ"
    f"|(?:{_alt(set(lex.TH_PARTICLES) - {'ครับผม', 'ครับ', 'ค่ะ'})}){_NOT_THAI_NEXT})"
)
# ... plus the playful spellings, only where context says they are particles
_TH_PART_LOOSE = f"(?:{_TH_PART}|(?:{_alt(lex.TH_PARTICLE_VARIANTS)}){_NOT_THAI_NEXT})"


def _alt_stretch(words) -> str:
    """Like _alt, with the last letter repeatable: hi -> hiii, hey -> heyyy."""
    return "|".join(re.escape(w) + "+" for w in sorted(words, key=len, reverse=True))


_GREETING_AUX = _alt(lex.EN_GREETING_AUX)
_EN_GREETING = re.compile(
    rf"^(?:{_alt_stretch(lex.EN_GREETINGS)})(?!\s*,?\s*world\b)"  # "Hello, World!" is a program
    rf"(?:(?:\s+(?:{_alt(lex.EN_GREETING_TAILS)}))?"  # "hi there," not "hi there is"
    rf"(?:\s*[,!.:;]+(?=\s|$)|\s*$|\s+{_TH_PART_LOOSE}(?=\s|$))"  # not hello.py
    rf"|(?:\s+(?:{_alt(t for t in lex.EN_GREETING_TAILS if t != 'all')})(?=\s))?"  # "hi there how do I"; "hi all my invoices" is content
    rf"(?:(?!\s+how\s+are\s+you\s+in\b)(?=\s+(?:{_alt(lex.EN_GREETING_NEXT)})\b)"  # "hello how are you in spanish"
    rf"|(?=\s+(?:{_GREETING_AUX})\s+(?:{_alt(lex.EN_GREETING_SUBJ)})\b))"
    rf"|(?=\s+(?:{_GREETING_AUX})\b)(?P<stay>))",  # "Hiya does not ...": an opener, but rule 3 keeps it
    re.IGNORECASE,
)
_EN_PREAMBLE = re.compile(
    rf"^(?:(?:{_alt(p for p in lex.EN_PREAMBLES if p.endswith(':'))})"
    rf"|(?:{_alt(p for p in lex.EN_PREAMBLES if not p.endswith(':'))})"
    rf"(?=\s+(?:{_alt(lex.EN_PREAMBLE_NEXT)})\b))",
    re.IGNORECASE,
)
_TH_VOCATIVE = f"(?:{_alt(lex.TH_VOCATIVES)})"
# นะ softens an opener only before a particle, a space or the end: อยากทราบว่านะโม... is นะโม.
_TH_SOFT = f"(?:{_alt(w for w in lex.TH_SOFTENERS if w != 'นะ')}|นะ(?={_TH_PART_LOOSE}|\\s|$))"
# Thai has no spaces, so an opener needs a right edge: not before ได้ที่ ("where can I ask
# further": สอบถามเพิ่มเติมได้ที่ไหน), and สอบถามเรื่อง not before นี้/นั้น/เดิม ("about this").
_TH_PREAMBLE_EDGE = "(?!(?<!ว่า)(?:เพิ่มเติม)?ได้ที่|(?<=เรื่อง)(?:นี้|นั้น|เดิม))"  # after ว่า: the question
# After an opener, ค่า/ฮับ/งับ before a Latin name or a number is the noun (ค่า GP: the GP fee,
# ฮับ USB-C), not a playful particle: the opener goes, the noun stays.
_TH_NOUN_NEXT = "(?:ค่า|ฮับ|งับ)(?=\\s*[A-Za-z0-9])"
_TH_PART_OPEN = f"(?:(?!{_TH_NOUN_NEXT}){_TH_PART_LOOSE})"
_TH_OPENER = (
    rf"(?:(?:{_alt(lex.TH_PREAMBLES)}){_TH_PREAMBLE_EDGE}{_TH_SOFT}*{_TH_PART_OPEN}?"
    rf"|(?:{_alt(lex.TH_PREAMBLES_SOFT)})"
    rf"(?:(?:{_TH_SOFT}+{_TH_PART_OPEN}?|{_TH_PART_OPEN})(?=\s|$)|{_TH_SOFT}*(?={_TH_NOUN_NEXT}))"
    rf"|(?:{_alt(lex.TH_HESITATIONS)})(?=\s))"
)
_TH_PREAMBLE = re.compile(f"^{_TH_OPENER}")
# After a greeting and its particle the admin goes (สวัสดีค่ะแอดมิน); พี่, น้อง and เจ้าหน้าที่
# only at the end or before an opener: "สวัสดีค่ะ น้อง 3 เดือน ไม่ยอมกินนม" is about a baby.
_TH_GREETING = re.compile(
    rf"^(?:(?:{_alt(lex.TH_GREETINGS)})(?:{_TH_PART_LOOSE}"
    rf"(?:\s*(?:{_alt(lex.TH_VOCATIVES_AGENT)})(?=\s|$)|\s*{_TH_VOCATIVE}(?=$|\s+{_TH_OPENER}))?"
    rf"|(?=\s|$)(?P<stay>))"  # no particle: an opener, but rule 3 keeps it ("สวัสดี ภาษาจีน" asks about it)
    rf"|{_TH_VOCATIVE}{_TH_PART_LOOSE}(?=\s|$))"
)
# Thanks first, then the question ("Thanks! And how do I ...", "ขอบคุณค่ะ แล้ว..."). The Thai
# one needs its particle: "ขอบคุณ ภาษาอังกฤษพูดว่าอะไร" asks about the word. Not "Thank U, Next"
# (a song), and not regards or sincerely: a message that opens with "Kind regards," asks about it. A "for"
# clause goes only when generic (EN_THANKS_FOR, or one lowercase word); any other one matches
# as "stay": rule 3 keeps it (ticket #4821, Delta Air Lines), is_ack still reads it as thanks.
_EN_THANKS_LEAD = re.compile(
    rf"^(?:{_alt(t for t in lex.EN_THANKS if t != 'thank u' and 'regards' not in t)})"
    rf"(?:\s+for\s+(?:{_alt(lex.EN_THANKS_FOR)}|(?-i:[a-z'-]+)|[^.!?,]{{1,60}}(?P<stay>)))?"
    rf"\s*[,.!]+(?=\s|$)",
    re.IGNORECASE,
)
_TH_THANKS_LEAD = re.compile(rf"^(?:{_alt(lex.TH_THANKS)})(?:(?:นะ)?{_TH_PART_LOOSE}|น้า)(?=\s)")
# A letter opener to a generic addressee: "Dear Sir/Madam," "Dear support team," (not "Dear Evan
# Hansen tickets", "Dear Amazon Customer,").
_DEAR_WHO = f"(?:{_alt(lex.EN_DEAR_ADDRESSEES)})"
_EN_DEAR = re.compile(rf"^dear\s+(?:{_DEAR_WHO}\s+){{0,3}}{_DEAR_WHO}\s*,(?=\s|$)", re.IGNORECASE)
_LEADING = (
    _EN_GREETING,
    _EN_DEAR,
    _EN_PREAMBLE,
    _TH_GREETING,
    _TH_PREAMBLE,
    _EN_THANKS_LEAD,
    _TH_THANKS_LEAD,
)
# What a removed opener leaves in front: separators glued to it, then spaces and stand-alone
# separators. A run glued to the next token starts it (:= --force ./gradlew !=); a "." or "-"
# before a letter or digit stays (.5 mg, -18, .NET).
_SEP = r"(?:[,!:;]|[.\-](?!\w))"
_LEAD_PUNCT = re.compile(rf"^{_SEP}*(?:\s|{_SEP}+(?=\s|$))*")

# "." needs a space after it: "common.thanks" is an identifier. An abbreviation's "." (vs., i.e.,
# a.k.a., Dr.) ends no sentence: "Dr. Tia", "i.e. TIA" are the subject.
_EN_THANKS = re.compile(
    rf"([.!?])(?<!\bvs\.)(?<!\.\w\.)(?<!\b(?:dr|mr|ms|st|jr|sr)\.)(?<!\bmrs\.)(?<!\bprof\.)(?:(?<=[!?])\s*|\s+)(?:{_alt(lex.EN_THANKS + lex.EN_SIGNOFFS)}|(?<=\.\s)(?:{_alt(lex.EN_CLOSINGS)}))"
    rf"[\s.!,]*$",
    re.IGNORECASE,
)
# English thanks, with an optional Thai particle, after a closed Thai clause ("ส่งกี่วันคะ thank you
# ค่ะ"); elsewhere "thank you" may be a title ("ขอเพลง thank you").
_EN_THANKS_TH = re.compile(
    rf"\s(?:{_alt(lex.EN_THANKS)})(?:\s*{_TH_PART_LOOSE})?[\s.!]*$", re.IGNORECASE
)
# Not after ว่า ("การ์ดเขียนว่า ขอบคุณน้า": the card's text). _closing_thanks decides on a bare one.
_TH_THANKS = re.compile(
    rf"\s(?<!กับ\s)(?<!หรือ\s)(?<!ว่า\s)(?<!\band\s)(?<!\bor\s)(?<!\bvs\s)"
    rf"(?:{_alt(lex.TH_THANKS)})(?P<tail>(?:นะ|น้า){_TH_PART_LOOSE}?|{_TH_PART_LOOSE})?[\s.!]*$"
)
_CLOSED = (*lex.TH_PARTICLES, "?", "!")


def _closing_thanks(m: re.Match) -> str:
    """Thai thanks at the end goes with its particle (ขอบคุณค่ะ), or bare after a closed clause
    ("ส่งกี่วันคะ ขอบคุณ"). Bare after anything else it may be the subject: "คำว่า ขอบคุณ",
    "สติกเกอร์ไลน์ ขอบคุณ"; ฝากด้วย/รบกวนด้วย even after a question ("ถอนได้ไหมคะ ฝากด้วย": deposit too)."""
    closed = m.string.endswith(_CLOSED, 0, m.start()) and m.group().lstrip().startswith("ขอบ")
    return "" if m["tail"] or closed else m.group()


def _no_en_thanks_th(s: str) -> str:
    # searched from near the end only: the pattern is tried at every space (IGNORECASE: slow to rule out)
    m = _EN_THANKS_TH.search(s, max(0, len(s) - 60))
    if not m or not s.endswith(_CLOSED, 0, m.start()):
        return s
    # after a Thai particle (not ? or !) a capital is typed on purpose: "เปิดเพลงค่ะ Thank You" names a song
    return (
        s
        if s[m.start() + 1].isupper() and not s.endswith(("?", "!"), 0, m.start())
        else s[: m.start()]
    )


# A name-particle (จ๊ะ) right after these is the name: "เพลงใหม่ของจ๊ะ", "ลูกชื่อจ๊ะ".
_NAMED_BY = ("ของ", "ว่า", "ชื่อ")


def _particles() -> str:
    """The particle alternation, each particle guarded against the words that end with it and
    against a leading vowel right before it (เจ้า is a word)."""
    out = []
    for p in sorted(lex.TH_PARTICLES, key=len, reverse=True):
        # checked after the literal, so every branch starts with one (fast to rule out)
        guard = "".join(
            f"(?<!{re.escape(w)})"
            for w in lex.TH_PARTICLE_WORDS
            if w.endswith(p) and len(w) > len(p)
        )
        out.append(
            re.escape(p)
            + f"(?<![\u0e40-\u0e44]{re.escape(p)})"
            + guard
            + ("บ*" if p == "ครับ" else "")
        )
    out += [
        f"{re.escape(p)}(?<=\\S{re.escape(p)})"
        + "".join(f"(?<!{w}{re.escape(p)})" for w in _NAMED_BY)
        + "(?=~*[\\s?!.]*$)"
        for p in lex.TH_PARTICLES_END_ONLY
    ]
    return "|".join(out)


# A run of particles, with any tilde after it (ส่งกี่วันคะ~); _drop_particle keeps it unless a
# clause ends right after it. (As a lookahead here, a long glued run was rescanned from each of
# its particles: quadratic.)
_TH_PARTICLE_END = re.compile(f"(?:{_particles()})+~*")
_CLAUSE_END = ",.!?;:)]\"'"


# Quoted or inline-code text is mentioned, not used ('ตอบว่า "ครับ"', `(ครับ|ค่ะ)$`): its
# filler is the subject, so nothing inside it is removed. A single quote right after or
# before a Latin letter or digit is an apostrophe (what's, users'), not a quote.
_MENTION = re.compile(
    '"[^"]{1,300}"|\u201c[^\u201d]{1,300}\u201d|`[^`]{1,300}`|\u2018[^\u2019]{1,300}\u2019'
    "|(?<![A-Za-z0-9])'[^']{1,300}'(?![A-Za-z0-9])"
)
_MENTION_CHAR = re.compile("[\"'`\u201c\u2018]")
_CODE_TICKS = re.compile(r"`+([^`]*)`+")  # a lone backtick is the subject ("escape a ` in md")


# Two particles joined by กับ / หรือ / and / or / vs are named, not used: "ค่ะ กับ คะ ใช้ต่างกันยังไง",
# "difference between ครับ and ค่ะ". One particle before หรือ is used: "ได้ไหมคะ หรือต้อง...".
_COORD = r"(?:กับ|หรือ|(?:and|or|vs)\b\.?)"
_COORD_AFTER = re.compile(rf"\s*{_COORD}\s*(?:นะ)?(?:{_alt(lex.TH_PARTICLES)})", re.IGNORECASE)
_COORD_BEFORE = re.compile(rf"(?:{_alt(lex.TH_PARTICLES)})\s*{_COORD}\s*(?:นะ)?$", re.IGNORECASE)


# A particle standing alone after these is the word being talked about: no clause ends in ว่า.
_NAMES_NEXT = ("ว่า", "พูด", "ลงท้ายด้วย")


def _drop_particle(m: re.Match) -> str:
    s, a, b = m.string, m.start(), m.end()
    nxt = s[b : b + 1]
    if nxt and not (nxt.isspace() or nxt in _CLAUSE_END):
        return m.group()  # glued to a word: not at the end of a clause
    if _COORD_AFTER.match(s, b) or _COORD_BEFORE.search(s, max(0, a - 24), a):
        return m.group()
    if s[a - 1 : a] == " " and s[max(0, a - 12) : a - 1].endswith(_NAMES_NEXT):
        return m.group()  # named, not used: "ผู้ชายพูด ค่ะ ได้ไหม", "ตอบว่า ครับ"
    return m.group() if _same_word_compared(s, a, b) else ""


def _same_word_compared(s: str, a: int, b: int) -> bool:
    """The same word with another particle across กับ/หรือ: "ไหมคะ กับ ไหมค่ะ" compares spellings.
    Only the same word: "ได้ไหมคะ หรือต้องสำรองจ่ายก่อน" is two questions."""
    lo = max(0, a - 40)  # a longer glued run is no word to compare
    w = s.rfind(" ", lo, a) + 1 or lo
    stem = s[w:a]
    if not stem:
        return False
    after, head = s[b : b + 80].lstrip(), s[max(0, w - 80) : w].rstrip()
    for c in ("กับ", "หรือ", "vs"):
        other = after[len(c) :].lstrip() if after.startswith(c) else ""
        if other.startswith(stem) and other[len(stem) :].startswith(lex.TH_PARTICLES):
            return True  # the first of the pair
        if stem.startswith(c):  # "หรือไหมค่ะ": the coordinator glued to the second
            word, left = stem[len(c) :], head
        elif head.endswith(c):
            word, left = stem, head[: -len(c)].rstrip()
        else:
            continue
        if word and left.endswith(tuple(word + p for p in lex.TH_PARTICLES)):
            return True  # the second of the pair
    return False


# A question about the words themselves: its greetings, thanks and particles are the subject
# ("สวัสดี ภาษาจีนพูดว่าอะไร", "Good morning, good evening: when to use each?"), so rule 3 stands down.
# Matched on the lowercased text, after a substring check (most messages fail it at once).
_ABOUT_HINTS = (
    "translat",
    "how ",
    "when to use",
    "sign",
    "พูดว่า",
    "แปลว่า",
    "เรียกว่า",
    "หมายความว่า",
    "สะกด",
    "เขียน",
)
_ABOUT_WORDS = re.compile(
    r"translat(?:e|ion)\b|how (?:do|would|should|can|to) (?:you |i |we )?(?:say|write|spell)\b"
    r"|when to use\b|\bsign[- ]?offs?\b|พูดว่า|แปลว่า|เรียกว่า|หมายความว่า|สะกด|เขียนแบบไหน|เขียนยังไง"
)


# ... except what closes the question: a particle right after its question word ("แปลว่าอะไรครับ")
# and thanks after its question mark ("how do you say 'thank you' in Thai? thanks!").
_Q_TAIL = re.compile(
    rf"(อะไร|ไหม|มั้ย|ยังไง|ไง|ไหน|เท่าไหร่|เท่าไร|หรือเปล่า|ป่าว)(?:{_particles()})[\s?!.]*$"
)
_EN_THANKS_AFTER_Q = re.compile(
    rf"\?\s*(?:{_alt(lex.EN_THANKS + lex.EN_SIGNOFFS + lex.EN_CLOSINGS)})[\s.!,]*$", re.IGNORECASE
)


def _q_tail(m: re.Match) -> str:
    """The question word without its particle, unless the particle is one side of a comparison
    ("เขียนแบบไหนถูก ไหมคะ หรือ ไหมค่ะ", "ได้ไหมคะ หรือ ได้ไหมค่ะ")."""
    s, a = m.string, m.start()
    w = (
        s.rfind(" ", 0, a) + 1
    )  # the word's start: a stem (ได้) or หรือ may come before the question word
    compared = any(_COORD_BEFORE.search(s, max(0, e - 24), e) for e in (a, w) if e)
    return m.group() if compared else m.group(1)


def _about_words(text: str) -> bool:
    low = text.lower()
    return any(h in low for h in _ABOUT_HINTS) and bool(_ABOUT_WORDS.search(low))


def _sub_unmentioned(rx: re.Pattern, text: str, drop) -> str:
    """rx.sub(drop, text), except where a match touches quoted or inline-code text."""
    spans = [m.span() for m in _MENTION.finditer(text)] if _MENTION_CHAR.search(text) else ()
    if not spans:
        return rx.sub(drop, text)
    ends = [b for _, b in spans]  # finditer spans are sorted and disjoint, so their ends ascend

    def keep_or_drop(m: re.Match) -> str:
        i = bisect_right(
            ends, m.start()
        )  # the only span that can touch m: the first ending after its start
        return m.group() if i < len(spans) and spans[i][0] < m.end() else drop(m)

    return rx.sub(keep_or_drop, text)


def strip_filler(text: str, keep: re.Pattern | None = None) -> str:
    """Rule 3: greetings and preambles at the start, thanks at the end, Thai particles
    (never inside quoted or inline-code text), then the inline-code backticks rule 2 kept.

    ``keep``: the glossary's pattern. A key at the start that runs past an opener keeps it,
    so a listed title that opens like chat ("Hello I Love You") is not cut.
    """
    if _about_words(text):
        s = _Q_TAIL.sub(_q_tail, text)
        if _MENTION.search(
            s
        ):  # the asked-about words are quoted, so thanks after "?" is the closer;
            s = _EN_THANKS_AFTER_Q.sub(
                "?", s
            )  # unquoted, it may be the subject ("...? Kind regards")
        return _SPACES.sub(" ", _CODE_TICKS.sub(r"\1", s)).strip()
    s = text
    for _ in range(4):  # "Hi! Quick question: ..." peels in rounds
        new = s
        for rx in _LEADING:
            m = rx.match(new)  # anchored: match() never scans past position 0
            # "stay": a greeting word that may be the subject ("Hiya does not ...") opens, not goes
            if (
                m
                and m.lastgroup != "stay"
                and not (keep and (k := keep.match(new)) and k.end() > m.end())
            ):
                new = new[m.end() :]
        if new == s:
            break
        s = new[_LEAD_PUNCT.match(new).end() :]
    if (
        s[:3].casefold() == "or " and s != text
    ):  # "Hi, or Dear, for a cover letter?": openers compared
        s = text
    for _ in range(3):  # "Thanks in advance. Cheers!" closes in layers: peel each
        new = _TH_THANKS.sub(_closing_thanks, _no_en_thanks_th(_EN_THANKS.sub(r"\1", s)))
        if new == s:
            break
        s = new
    s = _CODE_TICKS.sub(r"\1", _sub_unmentioned(_TH_PARTICLE_END, s, _drop_particle))
    return _SPACES.sub(" ", s).strip()


# ---------------------------------------------------------------- rule 4: glossary

_THAI_CHAR = re.compile("[฀-๿]")


_MAX_KEY = 200  # keeps the prefix-tree regex well inside Python's recursion limit
# A character that continues a Latin token: anything but whitespace and Thai (ใช้API ends at ้).
_GLUE = re.compile("[^\\s\u0e00-\u0e7f]")
_CLOSERS = re.compile("[)\\]\"'.,;:!?]*")


def _in_longer_token(s: str, a: int, b: int) -> bool:
    """The Latin hit s[a:b] is part of a URL, path, e-mail, file name or hyphenated ID.

    A whole token may sit inside one ( [ " ' and be followed by closing punctuation.
    """
    if (
        a
        and _GLUE.match(s, a - 1)
        and (s[a - 1] not in "([\"'" or (a > 1 and _GLUE.match(s, a - 2)))
    ):
        return True
    return bool(_GLUE.match(s, _CLOSERS.match(s, b).end()))


def _trie(words: list[str]) -> str:
    """An alternation shaped as a prefix tree: the regex engine follows one branch per
    character instead of trying every key, so thousands of keys stay linear in the text.
    Greedy optional tails make the longest key win."""
    root: dict = {}
    for w in words:
        node = root
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = {}

    def build(node: dict) -> str:
        alts = [re.escape(ch) + build(sub) for ch, sub in node.items() if ch]
        if not alts:
            return ""
        body = alts[0] if len(alts) == 1 else f"(?:{'|'.join(alts)})"
        return f"(?:{body})?" if "" in node else body

    return build(root)


def make_glossary(glossary) -> tuple[Callable[[str], str], re.Pattern | None]:
    """Rule 4: return a function that appends " (<full form>)" after each abbreviation, and
    the pattern that finds the keys (None for an empty glossary), for strip_filler's ``keep``.

    Keys and full forms go through rule 1 like the text, so a key typed with an en dash, ™
    or Thai digits still matches. Latin keys match whole tokens, case-insensitively: not
    inside a URL, path, e-mail, file name or hyphenated ID (api.example.com, COVID-19).
    A key in capitals that is also an everyday word (IT, US, OR: lexicon.EN_EVERYDAY_WORDS)
    matches only as typed in the glossary, or "fix it" would expand; in a message with Thai in
    it any case still does (ฝ่าย it), since an English pronoun is unlikely there.
    Thai keys of 3+ Thai characters match as substrings (Thai has no spaces: กยศกู้ได้);
    shorter ones (ทร, อย.) only when no Thai character touches them, or ทราบ and อร่อย
    would be split; a dotted one may touch the name after it (จ.เชียงใหม่) but not another
    dotted letter (ม.ค.). A 3+ character key still fires inside a longer abbreviation it starts
    (สปส in สปสช) unless that one is a key too: longest key wins. A match is left alone
    when its full form is already in the message. The abbreviation itself is kept:
    documents may use either form.
    """
    table: dict[str, str] = {}
    typed_as: dict[str, str] = {}  # everyday words only: the key's own capitals
    thai: list[str] = []
    latin: list[str] = []
    for key, full in glossary.items():
        if not isinstance(key, str) or not isinstance(full, str):
            raise TypeError("glossary keys and values must be str")
        typed = len(key.strip())
        key, full = normalize(key), normalize(full)  # rule 1, as the text gets (it also strips)
        if not key or not full:
            raise ValueError("glossary keys and values must be non-empty")
        if max(typed, len(key)) > _MAX_KEY:  # rule 1 can also lengthen a key (NFKC of U+FDFA: 18x)
            raise ValueError(f"glossary keys must be at most {_MAX_KEY} characters")
        if _THAI_CHAR.search(key):
            table[key] = full
            thai.append(key)
        else:
            table[key.casefold()] = full
            latin.append(key.casefold())
            if key.casefold() in lex.EN_EVERYDAY_WORDS and not key.islower():
                typed_as[key.casefold()] = key
    if not table:
        return (lambda text: text), None
    # 1-2 Thai characters (ทร, อย., ม.6) occur inside many words (ทราบ, อร่อย, หน่อย.): such a
    # key must touch no Thai character on either side.
    short = {k for k in thai if len(_THAI_CHAR.findall(k)) <= 2}
    # Thai first: a key holding a Thai letter is never shorter than a Latin key it starts with.
    parts = ([_trie(thai)] if thai else []) + (
        [rf"(?<!\w)(?i:{_trie(latin)})(?!\w)"] if latin else []
    )
    pattern = re.compile("|".join(parts))

    def expand(text: str) -> str:
        folded = text.casefold()
        any_case = not typed_as or bool(_THAI_CHAR.search(text))
        present: dict[str, bool] = {}  # one scan of the message per full form, not one per hit

        def repl(m: re.Match) -> str:
            hit = m.group(0)
            full = table.get(hit) or table.get(hit.casefold())
            if (
                full is None
            ):  # (?i) matches Turkish dotted/dotless I to i, casefold() does not: leave it
                return hit
            s, a, b = m.string, m.start(), m.end()
            if hit in short:
                # a dotted key may touch a Thai name after it (จ.เชียงใหม่), not another dotted letter (ม.ค.)
                glued = _THAI_CHAR.match(s, b) and not (hit[-1] == "." and s[b + 1 : b + 2] != ".")
                if (a and _THAI_CHAR.match(s, a - 1)) or glued:
                    return hit
            elif not _THAI_CHAR.search(hit) and _in_longer_token(s, a, b):
                return hit
            if not any_case and hit != typed_as.get(hit.casefold(), hit):
                return hit  # "fix it", "It is broken" with the key IT
            if full not in present:
                present[full] = full.casefold() in folded
            return hit if present[full] else f"{hit} ({full})"

        return pattern.sub(repl, text)

    return expand, pattern


# ---------------------------------------------------------------- rule 5: history carry-over

_TH_REF = re.compile(_alt(lex.TH_REF_MARKERS))
# Thai follow-ups: a leading แล้ว ("and then"; not แล้วแต่, "it depends"), or a closing ล่ะ/หละ
# ("what about ...?") after a leading ถ้า or after a name with no Thai in it (iPhone 16 Pro Max ล่ะ).
# Anywhere else a closing ล่ะ is emphasis (ทำไมยังไม่ได้เงินคืนล่ะ, ...เลยล่ะ) and แหละ always is;
# there only a message of up to 15 characters carries (สีดำล่ะ), unless it opens with a greeting or
# opener ("สวัสดีค่ะ สีดำล่ะคะ": a new question, see opens_topic).
_TH_FOLLOW = re.compile(
    r"^แล้ว(?!แต่)|^(?:(?:แต่)?ถ้า.*(?:ล่ะ|[^แ]หละ)|[^\u0e00-\u0e7f]+(?:ล่ะ|หละ))[\s?!.]*$"
)
# Not inside a hyphenated word ("this one-time fee", but "that one-- is it ..." points back); a
# leading "and", but not AND the operator.
_EN_REF = re.compile(rf"(?i)\b(?:{_alt(lex.EN_REF_MARKERS)})(?!-?\w)(?! of\b)")
_EN_AND = ("and ", "And ")
_TH_CLOSING_LA = re.compile(r"(?:ล่ะ|[^แ]หละ)[\s?!.]*$")
_SHORT_THAI_CHARS = 15
# Matched on at most _SHORT_THAI_CHARS characters, so its many ways to split a text stay cheap.
_TH_VAGUE = re.compile(
    rf"^(?:{_alt((*lex.TH_VAGUE_WORDS, *lex.TH_PARTICLES, *lex.TH_PARTICLE_VARIANTS))}|[\sๆ?!.,])+$"
)
_SHORT_TOKENS = 4
# Past these a message stands on its own, marker or not ("this is the error I get: ...").
_LONG_THAI_CHARS = 40
_LONG_TOKENS = 12
_PRONOUN_TOKENS = 8
# "what else?", "any other option?", "is there another one" point back in up to 12 words; a
# lower-case message of up to 8 words about "the <thing>" ("what about the price?") does too.
_ELSE_TOKENS = 12
_THE_TOKENS = 8
_EN_ELSE = re.compile(r"(?i)\b(?:else|other|another|besides|also)\b")
_EN_THE = re.compile(r"(?i)\bthe\b")
_CAP_OR_DIGIT = re.compile("[A-Z0-9]")
_EN_PRONOUN = re.compile(
    rf"(?i)\b(?:{_alt(lex.EN_PRONOUNS)})(?![\w-])"
    # "there" as a place, not the existential "is there" / "there were"
    r"|(?<!\bis )(?<!\bare )(?<!\bwas )(?<!\bwere )(?<!\bhas )(?<!\bhave )"
    r"\bthere\b(?! (?:is|are|was|were|be|been)\b)"
)
_EN_WORD = re.compile(r"[a-z']+")
# Letters outside Latin and Thai. The length rule is tuned for English and Thai: Chinese has no
# spaces (any message is one token) and a short Russian question is complete.
_OTHER_LETTER = re.compile("[^\\W\\d_A-Za-z\u00c0-\u024f\u0e00-\u0e7f]")  # é in Pokémon is Latin
_OPENERS = (_EN_GREETING, _EN_DEAR, _EN_PREAMBLE, _TH_GREETING, _TH_PREAMBLE)
# particles too: rule 3 keeps one glued to ๆ (ครับๆ, ค่ะๆ), and is_ack reads it without the ๆ;
# greetings too: rule 3 keeps one with no particle ("สวัสดี"); and vocatives, which rule 3 keeps
# after a greeting unless an opener follows ("สวัสดีค่ะ พี่ ขอบคุณค่ะ" -> "พี่")
_ACK_WORDS = (
    lex.ACKS
    + lex.EN_THANKS
    + lex.EN_CLOSINGS
    + lex.TH_THANKS
    + lex.TH_PARTICLES
    + lex.TH_GREETINGS
    + lex.TH_VOCATIVES
)
# Each piece must read one way only, or a failed match backtracks over every split (exponential):
# a run of 5s is taken whole, and "ok thanks" is left to its two halves, "ok" and "thanks".
_ACK_PIECES = [w for w in _ACK_WORDS if not (" " in w and set(w.split(" ", 1)) <= set(_ACK_WORDS))]
# Check and cross marks (rule 2 keeps them: notation) count as separators here: "ok ✔". A k run is
# laughter from 5 up (rule 1 keeps a run that starts its token); KKK may be the subject.
_ACK_ONLY = re.compile(
    rf"(?i)^(?:(?:{_alt(_ACK_PIECES)})(?![a-z])|5{{3,}}(?!5)|k{{5,}}(?![a-z])"
    rf"|[\s,.!?~:;\u2713-\u2718-])+$"
)


def _no_emoticons(text: str) -> str:
    """Every ^^ and ^_^ as a space, the ones rule 2 keeps ("hi^^", "ok^^") too."""
    return text.replace("^_^", " ").replace("^^", " ") if "^" in text else text


def opens_topic(text: str) -> bool:
    """The message starts with a greeting or an "I'd like to ask" opener: a new question."""
    text = _no_emoticons(text)
    return any(rx.match(text) for rx in _OPENERS)


def is_ack(text: str) -> bool:
    """Only an acknowledgement ("ok thanks", "555 โอเค", "ค่ะๆ", "Thanks for checking on that!"),
    after rules 1-3."""
    # ๆ repeats the word before it (โอเคๆ, ฮ่าๆ); not a separator, or ขอบคุณมากๆ reads two ways
    text = _no_emoticons(text).replace("ๆ", "")
    m = _EN_THANKS_LEAD.match(text)  # rule 3 keeps a "for" clause that may name something
    rest = text[m.end() :] if m else text
    return (m is not None and not rest.strip()) or bool(_ACK_ONLY.match(rest))


def _without_bare_filler(text: str, opened: bool) -> str:
    """The text without a leading Thai greeting or closing thanks that rule 3 kept for want of a
    particle ("หวัดดี ...", "... ขอบคุณ"): rule 5 decides as if it were gone. Not when it may be the
    subject: in a question about words ("ภาษาจีนพูดว่า ขอบคุณ") or after กับ/หรือ/ว่า ("ขอบใจ หรือ ขอบคุณ").
    In an opened message, also without the vocative rule 3 keeps after the greeting ("สวัสดีครับพี่
    แล้ว..."), so it hides no marker; there only markers count, so the shorter text changes nothing else."""
    if _about_words(text):
        return text
    for words in (lex.TH_GREETINGS, lex.TH_VOCATIVES if opened else ()):
        for w in words:
            if text.startswith(w + " "):
                text = text[len(w) + 1 :]
                break
    m = _TH_THANKS.search(text)
    return text[: m.start()] if m else text


def _ack_then_follow(text: str) -> bool:
    """ "โอเค แล้วถ้า…ล่ะ": rule 3 leaves the ack in front of a what-about follow-up."""
    head, _, rest = text.partition(" ")
    end = rest.rstrip(" ?!.")
    return (
        end.endswith(("ล่ะ", "หละ"))
        and not end.endswith("แหละ")
        and is_ack(head)
        and bool(_TH_FOLLOW.search(rest))
    )


def needs_history(text: str, *, opened: bool = False) -> bool:
    """Rule 5 trigger: the cleaned message points back at an earlier turn.

    Thai: a reference marker or follow-up form, or a short message that names nothing ("ราคา
    เท่าไหร่"), ends in ล่ะ ("สีดำล่ะ") or only acknowledges. Short alone is not enough: "บัตรหายทำไง" is a question of its
    own, and an unrelated earlier message took BM25 nDCG@10 on such messages from 0.088 to 0.003
    (docs/short-thai-history-plan.md). English: a reference
    marker, a pronoun in a message of at most 8 words ("who directed it?"), at most 4
    function words ("how much?"), else/other/another/besides/also in at most 12 words ("what
    else?"), or "the" in a lower-case message of at most 8 words ("what about the price?"). A
    short English message with a word of its own ("refund policy?") is a question of its own:
    measured on TopiOCQA, QReCC and with unrelated history.

    ``opened``: the message began with a greeting or opener, so only a marker counts.

    shortcut: word heuristics only; a pronoun that points inside its own message ("... UA857,
    is it delayed?") still pulls in the previous turn. Upgrade: a conversational Thai set.
    """
    if _THAI_CHAR.search(text):
        text = _without_bare_filler(text, opened)
        size = len(_SPACES.sub("", text))
        if size > _LONG_THAI_CHARS:
            return False
        marker = bool(_TH_REF.search(text) or _TH_FOLLOW.search(text) or _ack_then_follow(text))
        if marker or opened or size > _SHORT_THAI_CHARS:
            return marker
        return bool(_TH_VAGUE.match(text) or _TH_CLOSING_LA.search(text)) or is_ack(text)
    tokens = len(text.split())
    if tokens > _LONG_TOKENS:
        return False
    if _EN_REF.search(text) or text.startswith(_EN_AND):
        return True
    if opened or _OTHER_LETTER.search(text):
        return False
    if tokens <= _PRONOUN_TOKENS and _EN_PRONOUN.search(text):
        return True
    words = _EN_WORD.findall(text.lower())
    if tokens <= _SHORT_TOKENS and words and all(w in lex.EN_FUNCTION_WORDS for w in words):
        return True
    if tokens <= _ELSE_TOKENS and _EN_ELSE.search(text):
        return True
    return (
        tokens <= _THE_TOKENS and bool(_EN_THE.search(text)) and not _CAP_OR_DIGIT.search(text[1:])
    )
