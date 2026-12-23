from __future__ import annotations

import pytest

from nrag import to_document, to_query
from nrag.rules import normalize


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("มากกกก", "มาก"),
        ("goooood", "good"),
        ("relaxxxxx", "relax"),  # an x run inside a word is a stretch, not a size
        ("boxxxxes", "boxes"),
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
        ("น้\u0e4dา", "น้ำ"),  # tone mark, then split sara am
        ("น\u0e4d้า", "น้ำ"),  # split sara am with the tone mark inside
        ("ก่่", "ก่"),  # duplicated tone mark
        ("a   b\n\tc", "a b c"),
        ("\uff58\u00b2", "x\u00b2"),  # fullwidth x normalized, superscript kept
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "น้ำ",  # NFKC alone would split sara am into nikhahit + aa
        "ทำงานที่บ้าน",
        "xxxl shirt",  # clothing size, not an elongation
        "aaa battery",
        "type iii diabetes",
        "Mississippi coffee bookkeeper",
        "user@mail.com",
        "path/to/fileeee",
        "snake_case_nameee",
        "10:00 meeting",
        "10\u2076 cells",  # 10^6: NFKC would turn it into 106
        "2\u00b3 = 8",
        "H\u2082O",
        "x\u00b2 + y\u00b2",
        "solve 2\u02e3 = 8",  # letter superscripts: NFKC would read 2^x as 2x
        "derivative of e\u02e3",
        "what does x\u1d62 mean",  # subscript i, not the Greek letter xi
        "p\u02b0 aspirated",
    ],
)
def test_normalize_leaves_alone(text):
    assert normalize(text) == text


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("hmmmm ok", "hmm ok"),
        ("ดีีีีมาก", "ดีมาก"),  # repeated above-vowel
        ("จ้าาาา", "จ้า"),
        ("ดีๆๆๆๆ", "ดีๆ"),  # repeated mai yamok
        ("a\u00a0b", "a b"),  # no-break space
        ("\u200e\ufeffhello\u2066", "hello"),  # bidi marks and BOM
        ("line1\r\nline2", "line1 line2"),
    ],
)
def test_normalize_more(raw, expected):
    assert normalize(raw) == expected


# --- research pitfalls (normalization_pitfalls.json): legit repeats must survive ---------


@pytest.mark.parametrize(
    "text",
    [
        "ร้านอาหารแถวถนนนิมมานเหมินท์",  # ถนน + นิมมาน: three น across a word boundary
        "ถนนนนทรี",  # ถนน + นนทรี: four น, a real road
        "คอนโดในนนทบุรี",  # ใน + นนทบุรี
        "ยังงงอยู่เลย",  # ยัง + งง
        "ถนนนี้ไปไหน",
        "สสส. รับสมัครงานไหม",
        "https://example.com/wiki/มากกกก",  # nothing inside a URL is touched
        "Schifffahrt",
        "louis xviii",
        "สี #ffffff",
        "เพลงของ xxxtentacion",
        "zzzquil ใช้ยังไง",
        "ซื้อถ่านaaa 4 ก้อน",
        "ขอไซส์ xxxl, xxl ค่ะ",
        "aaa-battery ราคา",
        "xxxxl hoodie in stock?",  # a run that starts the token is a size or a code, not a stretch
        "is ffffff the same as fff in css",
        "ไซส์xxxxlมีไหม",  # a size glued to Thai is still a size
        "เสื้อไซส์xxxxxlอกกี่นิ้ว",
        "มีไซส์ Xxxxxl ไหม",
        "size xxxxs please",
        "ㅋㅋㅠㅠ",  # Korean jamo laughter: NFKC would turn it into conjoining jamo
    ],
)
def test_normalize_keeps_legit_repeats(text):
    assert normalize(text) == text


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("ป่​ู", "ปู่"),  # zero-width removed before NFKC: canonical order
        ("เเมวน่ารัก", "แมวน่ารัก"),  # เเ typed for แ
        ("ท่ีไหน", "ที่ไหน"),  # tone mark typed before the upper vowel
        ("นำ้", "น้ำ"),  # tone mark typed after sara am
        ("ขอบคุณค่าา", "ขอบคุณค่า"),  # a doubled vowel is never Thai
        ("ดีๆๆ", "ดีๆ"),
        ("ดีมากกกกก", "ดีมาก"),
        ("ข้อ①②ต่างกันยังไง", "ข้อ 1 2 ต่างกันยังไง"),  # circled numbers must not merge into 12
        ("ใช้แป้ง 1½ ถ้วย", "ใช้แป้ง 1 1/2 ถ้วย"),  # 1½ must not become 11\u20442
        ("iPhone™ 15 Pro", "iPhone 15 Pro"),  # ™ would glue TM onto the name
        ("ERR\u20100001 ล็อกอินไม่ได้", "ERR-0001 ล็อกอินไม่ได้"),  # unicode hyphen folded
        ("สวัสดีㅤ", "สวัสดี"),  # Hangul filler is invisible
        ("so\u00a0goooood", "so good"),
    ],
)
def test_normalize_pitfalls(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("refund\x85policy", "refund policy"),  # NEL is a line break: never glue words
        ("refund—how long?", "refund—how long?"),  # em dash is punctuation, not a hyphen
        ("2019\u20132020", "2019-2020"),  # en dash in a range
        ("\u22125 °C", "-5 °C"),  # minus sign
    ],
)
def test_normalize_dashes_and_line_breaks(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("it is so slowwww.", "it is so slow."),  # sentence punctuation is not an ID marker
        ("pleaseeee…", "please..."),
        ("(helppppp)", "(help)"),
        ("questionnnn: how?", "question: how?"),
        ("build abcccc1.", "build abcccc1."),  # still an ID inside the punctuation
        ("set x_yyyy.", "set x_yyyy."),
        ("meet at 10:30.", "meet at 10:30."),
        ("color #ffffff.", "color #ffffff."),
    ],
)
def test_edge_punctuation_does_not_protect_a_word(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("I\u2019d like to know how", "I'd like to know how"),  # iOS smart punctuation
        ("I can\u00b4t login", "I can't login"),
        ("\u201cquoted\u201d \u2018text\u2019", "\"quoted\" 'text'"),
        (
            "format yyyy-mm-dd in python",
            "format yyyy-mm-dd in python",
        ),  # a format code, not elongation
        ("Qual o nº do protocolo?", "Qual o nº do protocolo?"),
        ("25ºC storage", "25ºC storage"),
        ("نرم‌افزار", "نرم‌افزار"),  # Persian ZWNJ
        ("ຈຳນວນ", "ຈຳນວນ"),  # Lao sara am stays whole
        ("ab‌cd ก‌ข", "abcd กข"),  # ZWNJ is noise in Latin and Thai
    ],
)
def test_normalize_scripts_and_punctuation(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        # a stretched Latin run (3+ of a letter) is one letter, or two where that spells a
        # common English word with a double letter
        ("pleeease", "please"),
        ("goood", "good"),
        ("thankssss", "thanks"),
        ("sooooo", "so"),
        ("diabeeeetes", "diabetes"),
        ("refuuuund", "refund"),
        ("urgenttttt", "urgent"),
        ("coffeeeee", "coffee"),
        ("cofffffee", "coffee"),
        ("billllll", "bill"),
        ("cooooool", "cool"),
        ("goodddd", "good"),
        ("passsssword", "password"),
        ("happpppy", "happy"),
        ("eggggg", "egg"),
        ("appppp", "app"),
        ("stresssss", "stress"),
        ("seeeeds", "seeds"),
        ("Pleeease", "Please"),
        ("Helllllo", "Hello"),
        ("why is it sooo slooow", "why is it sooo slow"),  # 4-letter tokens keep their run
        # names users stretch on their own double letter
        ("Shopeeee", "Shopee"),
        ("Facebooook", "Facebook"),
        ("Whatsapppp", "Whatsapp"),
        ("Bluetooooth", "Bluetooth"),
        ("messengerrrr", "messenger"),
        ("yahooooo", "yahoo"),
    ],
)
def test_stretched_latin_word_is_restored(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Mississippi coffee bookkeeper",
        "aaa battery",
        "type iii",
        "xxxl shirt",
        "zzzzz",
        "GOOOOD",
        "abcccc1",
    ],
)
def test_unstretched_or_coded_latin_is_kept(text):
    assert normalize(text) == text


@pytest.mark.parametrize(
    "text", ["size xxxxl", "size XXXXL", "มีไซส์ Xxxxxl ไหม", "ไซส์xxxxlมีไหม", "xxxxxs-xxxxl shirts"]
)
def test_a_size_is_the_same_in_the_query_and_the_document(text):
    assert to_query(text) == to_document(text) == text
