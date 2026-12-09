from __future__ import annotations

import pytest

from nrag.rules import normalize


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("มากกกก", "มาก"),
        ("goooood", "good"),
        ("book", "book"),
        ("1000", "1000"),
        ("ERR-0001", "ERR-0001"),
        ("A111", "A111"),
        ("Chapter III", "Chapter III"),
        ("www.example.com", "www.example.com"),
        ("รร.ไหนดี", "รร.ไหนดี"),
        ("๒๕๖๗", "2567"),
        ("a\u200bb", "ab"),
        ("\uff46\uff55\uff4c\uff4c", "full"),
        ("น้\u0e4dา", "น้ำ"),   # tone mark, then split sara am
        ("น\u0e4d้า", "น้ำ"),   # split sara am with the tone mark inside
        ("ก่่", "ก่"),           # duplicated tone mark
        ("a   b\n\tc", "a b c"),
        ("\uff58\u00b2", "x\u00b2"),   # fullwidth x normalized, superscript kept
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "น้ำ",              # NFKC alone would split sara am into nikhahit + aa
        "ทำงานที่บ้าน",
        "xxxl shirt",       # clothing size, not an elongation
        "aaa battery",
        "type iii diabetes",
        "Mississippi coffee bookkeeper",
        "user@mail.com",
        "path/to/fileeee",
        "snake_case_nameee",
        "10:00 meeting",
        "10\u2076 cells",     # 10^6: NFKC would turn it into 106
        "2\u00b3 = 8",
        "H\u2082O",
        "x\u00b2 + y\u00b2",
    ],
)
def test_normalize_leaves_alone(text):
    assert normalize(text) == text


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("hmmmm ok", "hmm ok"),
        ("ดีีีีมาก", "ดีมาก"),        # repeated above-vowel
        ("จ้าาาา", "จ้า"),
        ("ดีๆๆๆๆ", "ดีๆ"),          # repeated mai yamok
        ("a\u00a0b", "a b"),          # no-break space
        ("\u200e\ufeffhello\u2066", "hello"),  # bidi marks and BOM
        ("line1\r\nline2", "line1 line2"),
    ],
)
def test_normalize_more(raw, expected):
    assert normalize(raw) == expected
