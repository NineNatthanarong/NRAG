"""Model-free retrieval: search your chunks with BM25, the query cleaned by ``to_query``.

    from nrag.retrieve import Index, Session

    index = Index()
    index.add(chunks, ids)                                   # titles=... optional
    hits = index.search(message, k=5, history=earlier_user_messages)   # [(id, score), ...]

    chat = Session(index)              # or let it keep the conversation (uses titles)
    hits = chat.search(message, k=5)   # chat.reset() for a new one

``search`` returns a list of (id, score), best first, 10 of them unless ``k`` says otherwise.
``add`` returns None: the ids are the ones you pass, or 0, 1, 2, ... in the order added.

No model, no network, standard library only. Documents go through ``to_document``,
queries through ``to_query``. A query without Thai is ranked by reciprocal-rank fusion
of three BM25 runs: Snowball-stemmed words re-scored by score regularisation, character
4-grams (typos, word variants), and stemmed words expanded by RM3 feedback;
``Index(variants=True)`` also matches word families and one-letter typos. A query with
Thai is ranked by BM25 over Thai words and character bigrams, its question words left out,
plus a title boost. When documents have titles, the first 100 are then re-ranked by two
rules: the document's title is in the query as whole words, and the document holds the kind
of answer asked (a date for "when", a number for "how many"). A title also counts when the
query spells it another way of the same sound or adds or drops a class noun ("ประเทศ"), and
the passages of a named article get the same credit for the title's own words. In a long
Thai message character bigrams count less and rare words more. Thai words come from pythainlp's
dictionary segmenter when it is installed (``pip install nrag[thai]``); without it Thai is
matched by character bigrams alone and question words stay in.
The settings were picked on tuning splits of SciFact, NFCorpus, FiQA and MIRACL-th.
"""

from __future__ import annotations

import heapq
import math
import re
import sys
import unicodedata
from array import array
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from functools import lru_cache
from itertools import accumulate
from operator import itemgetter

from ._snowball import EnglishStemmer
from ._variants import family, near
from .cleaner import to_document, to_query

# Lucene's English stop set: small on purpose, idf takes care of the rest.
STOP = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their "  # noqa: SIM905
    "then there these they this to was will with".split()
)
_WORD = re.compile(r"([\u0e00-\u0e7f]+)|[^\W\u0e00-\u0e7f]+")  # a Thai run, or a word
_TOKEN = re.compile(_WORD.pattern + r"|\S")  # ... or any other mark
_THAI = re.compile(r"[\u0e00-\u0e7f]")

K1, B = 0.9, 0.75  # BM25
DEPTH = 1000  # documents per run before fusion
RRF_K = 60
REG_DEPTH, REG_ALPHA, REG_KNN = 100, 0.3, 10  # score regularisation
FB_DOCS, FB_TERMS, FB_LAM = 10, 10, 0.7  # RM3
FAMILY_W = 0.2  # variants=True: what a word of the same family counts, as a share of a match
TH_K1 = 0.6  # Thai: k1 of the text when Index(k1=None)
TITLE_W, TITLE_B = 0.3, 0.5  # Thai: title-only BM25 added at TITLE_W
RERANK_DEPTH = 100  # Thai: documents the rules below may move
TQ_W, TQ_MIN = 0.1, 3  # Thai, titles given: bonus when the title (>= TQ_MIN chars) is in the query
ATYPE_W = 0.3  # Thai, titles given: bonus when the document holds the kind of answer asked
COUNT_W = 0.2  # Thai, titles given: bonus when a number is followed by the unit asked for
PLACE_W = 0.05  # ... when "where" is asked and the document has a word for a kind of place
LONG_N = 10  # Thai: a message of more words than this is "long"; y goes 0 -> 1 with length
LONG_IDF, LONG_K1, QTF_K = 0.5, 0.6, 4.0  # long: idf ** (1 + .5y), k1 + .6y, repeats saturate
PAIR_MIN = 0.05  # long: character bigrams weighing less than this are not searched
TOPIC_W = 0.6  # Thai, titles given: how far a named article's passages share the title's credit
LINK_W, LINK_MIN, LINK_LEN, LINK_MAX = 0.6, 0.25, 14, 5  # Thai: titles named in another form
SYN_MAX = 40  # Thai: synonyms are left out of messages of more words than this
NORM_CACHE = 8  # length norms kept per field: k1 changes with the length of a long message
# Class nouns a Thai name is said with or without: "(ประเทศ)ญี่ปุ่น". Longest first.
CLASS_NOUNS = tuple(
    sorted(
        "ประเทศ จังหวัด อำเภอ เขต เมือง กรุง นคร แคว้น รัฐ มณฑล เกาะ แม่น้ำ ภูเขา ภาษา ศาสนา ลัทธิ "  # noqa: SIM905
        "ชาว นาย นาง นางสาว พระ สมเด็จ บริษัท โรค ธาตุ ดาว ต้น นก ปลา สัตว์ วัด สาธารณรัฐ "
        "ราชอาณาจักร สหพันธรัฐ วิชา การ ความ เครื่อง ภาพยนตร์ เพลง ละคร วง สงคราม พรรค คณะ กีฬา "
        "อาณาจักร ราชวงศ์ จักรวรรดิ องค์การ สถานี".split(),
        key=len,
        reverse=True,
    )
)
# Thai question words and sentence particles, listed from grammar (t4 research round).
QWORDS = frozenset(
    "อะไร ใคร ไหน ที่ไหน เมื่อไหร่ เมื่อไร เมื่อใด เมื่อไหร ไหร่ กี่ อย่างไร ยังไง ไง ไหม มั้ย "  # noqa: SIM905
    "หรือไม่ หรือเปล่า เปล่า เท่าไร เท่าไหร่ เท่าใด ใด ทำไม บ้าง คือ ครับ ค่ะ คะ นะ จ้ะ จ๊ะ".split()
)
_WHEN_Q = re.compile(
    r"เมื่อไหร่|เมื่อไร|เมื่อใด|เมื่อไหร|ปีใด|ปีไหน|ปีอะไร|ปีที่เท่าไร|วันที่เท่าไร|วันไหน|วันใด|ช่วงไหน"
    r"|ช่วงใด|พ\.ศ\.ใด|ค\.ศ\.ใด|\bwhen\b"
)
_NUM_Q = re.compile(r"(?<!เ)กี่|เท่าไร|เท่าไหร่|เท่าใด|how many|how much")  # not เกี่ยว ("about")
_DATE = re.compile(
    r"(?<![0-9])(1[0-9]{3}|2[0-9]{3})(?![0-9])|พ\.ศ\.|ค\.ศ\.|มกราคม|กุมภาพันธ์|มีนาคม|เมษายน"
    r"|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม"
)
_DIGIT = re.compile(r"[0-9\u0e50-\u0e59]")
_WHERE_Q = re.compile(r"ที่ไหน|ที่ใด|แห่งใด|แห่งไหน|(จังหวัด|ประเทศ|เมือง|รัฐ|ทวีป|เกาะ)(ใด|ไหน|อะไร)")
_PLACE = re.compile(r"ตั้งอยู่|จังหวัด|อำเภอ|ประเทศ|เมือง|รัฐ|มณฑล|กรุง")
_DIGIT_F, _DATE_F, _LEAD_F, _PLACE_F = 1, 2, 4, 8  # per-document flags
# "How many" names its classifier: กี่คน is answered by "12 คน", กี่หลัง by "12 หลัง".
_CLASSIFIER_Q = re.compile(r"(?<!เ)กี่\s*([ก-ฮเ-ไ][\u0e00-\u0e7f]*)")
_COUNT = re.compile(  # a number, and the start of what follows it
    r"(?:[0-9\u0e50-\u0e59][0-9\u0e50-\u0e59,.]*|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ)(?=\s*(\S.{0,19}))"
)
_SCALE = r"(?:พัน|หมื่น|แสน|ล้าน)?\s*"
# Any other question of amount: what is measured -> the units that measure it.
_UNITS = tuple(
    (re.compile(asked), units)
    for asked, units in (
        ("สูง|ยาว|ลึก|กว้าง|ระยะ", r"เมตร|กิโลเมตร|กม\.|ม\.|ฟุต|เซนติเมตร|ซม\.|ไมล์"),
        ("พื้นที่|ขนาดเท่า", r"ตารางกิโลเมตร|ตร\.กม|ตารางเมตร|ไร่|เอเคอร์|เฮกตาร์"),
        ("ประชากร|จำนวนคน", "คน|ล้านคน"),
        ("หนัก", r"กิโลกรัม|กก\.|ตัน|กรัม|ปอนด์"),
        ("ราคา|เงิน|มูลค่า|รายได้|งบ", "บาท|ดอลลาร์|ยูโร|ปอนด์|เยน|ล้าน"),
        ("อุณหภูมิ|ร้อน|หนาว", "องศา|°"),
        ("อายุ|นาน", "ปี|เดือน|วัน|ชั่วโมง|นาที"),
        ("เร็ว", r"กิโลเมตรต่อ|กม\./|ต่อชั่วโมง|นอต|ไมล์ต่อ"),
    )
)
_SPACE = re.compile(r"\s+")
_PAREN = re.compile(r"\s*\(.*?\)\s*$")  # "Mercury (planet)" is also "Mercury"
_QPUNCT = re.compile("[?!.,\"'\u201c\u201d]+")


# Letters by sound: tone marks and short-vowel marks dropped, then letters that share a sound
# or that loanwords swap (ช/ซ, ก/ค, ด/ต/ท, บ/ป/พ/ฟ, ล/ร, short/long vowels) made one.
_SILENT = re.compile("[ก-ฮ][\u0e34\u0e38]?\u0e4c")  # a letter silenced by the karan mark
_DOUBLE = re.compile(r"([ก-ฮ])\1")
_SOUND = str.maketrans(
    {c: "" for c in "\u0e48\u0e49\u0e4a\u0e4b\u0e47\u0e3a\u0e4d\u0e30\u0e31"}
    | dict.fromkeys("ศษซชฉจฌ", "ส")
    | dict.fromkeys("ขกฆ", "ค")
    | dict.fromkeys("ดตถฐฎฏฑฒธ", "ท")
    | dict.fromkeys("บปผฟฝภ", "พ")
    | {"ณ": "น", "ญ": "ย", "ล": "ร", "ฬ": "ร", "ไ": "ใ"}
    | {"\u0e35": "\u0e34", "\u0e36": "\u0e34", "\u0e37": "\u0e34", "\u0e39": "\u0e38"}
)


@lru_cache(maxsize=1 << 18)
def _stem(word: str) -> str:
    return EnglishStemmer().stemWord(word)  # a fresh stemmer: it keeps state while it works


@lru_cache(maxsize=1)
def _thai_segmenter() -> Callable[..., list[str]] | None:
    """pythainlp's word_tokenize (dictionary maximal matching) if installed, else None."""
    try:
        from pythainlp.tokenize import word_tokenize
    except ImportError:
        return None
    return word_tokenize  # type: ignore[no-any-return]


def _segment(run: str) -> list[str]:
    """A Thai run as dictionary words; [] without pythainlp."""
    seg = _thai_segmenter()
    if seg is None:
        return []
    return [w for w in seg(run, engine="newmm", keep_whitespace=False) if w.strip()]


def _word_term(word: str) -> str:
    """The index term of a word. A two-letter Thai word gets a mark, so that it is not taken
    for the same character bigram inside a longer word."""
    return word + " " if len(word) == 2 and _THAI.search(word) else word


def _thai(run: str) -> list[str]:
    """A Thai run as dictionary words (if pythainlp is installed) plus character bigrams."""
    return [_word_term(w) for w in _segment(run)] + (
        [run[i : i + 2] for i in range(len(run) - 1)] or [run]
    )


def _strip_qwords(text: str) -> str:
    """The text with Thai question words blanked out; unchanged without pythainlp, as a
    question word cannot be told from a part of a longer word ("กี่" in "เกี่ยว")."""
    if _thai_segmenter() is None:
        return text
    return " ".join(
        "".join(" " if w in QWORDS else w for w in _segment(m.group())) if m.group(1) else m.group()
        for m in _WORD.finditer(text)
    )


def _tokens(text: str) -> list[str]:
    """Whole tokens, whitespace dropped: Thai words (a Thai run is one token without
    pythainlp), other words, and each other mark."""
    out: list[str] = []
    for m in _TOKEN.finditer(text):
        out += (_segment(m.group()) or [m.group()]) if m.group(1) else [m.group()]
    return out


def _sound(text: str) -> str:
    """A key two Thai spellings of one sound share: "จ็อบส์" and "จ๊อบส์"."""
    return _DOUBLE.sub(r"\1", _SILENT.sub("", text).translate(_SOUND))


def _bare(name: str) -> str:
    """The name without the class noun in front of it; "" when it has none."""
    for c in CLASS_NOUNS:
        if name.startswith(c) and len(name) - len(c) >= 4:
            return name[len(c) :]
    return ""


def _counted(text: str) -> str:
    """What follows each number of a document, one per line: "12 รูป" gives "\\nรูป"."""
    return "".join(f"\n{m.group(1)}" for m in _COUNT.finditer(text))


def _count_asked(query: str) -> re.Pattern[str] | None:
    """What _counted holds in a document that answers the query's question of amount: the
    classifier after กี่, else a unit of what is measured. None if it asks for neither."""
    m = _CLASSIFIER_Q.search(query)
    if m:
        words = _segment(m.group(1))
        return re.compile(f"\n{_SCALE}{re.escape(words[0])}") if words else None
    if _NUM_Q.search(query):
        for asked, units in _UNITS:
            if asked.search(query):
                return re.compile(f"\n{_SCALE}(?:{units})")
    return None


def _title_keys(title: str) -> set[str]:
    """The title, spaces dropped, with and without a trailing "(...)"."""
    return {_SPACE.sub("", title), _SPACE.sub("", _PAREN.sub("", title))}


def _title_in(title: str, q: str, edges: set[int]) -> bool:
    """The title (or the title without a trailing "(...)"), spaces dropped, is a run of whole
    tokens of ``q``: it starts and ends on ``edges``, so "วัด" is not in "จังหวัด"."""
    for key in _title_keys(title):
        i = q.find(key) if len(key) >= TQ_MIN else -1
        while i >= 0:
            if i in edges and i + len(key) in edges:
                return True
            i = q.find(key, i + 1)
    return False


def _words(text: str) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []
    for m in _WORD.finditer(unicodedata.normalize("NFC", text).lower()):
        if m.group(1):
            out += [(t, True) for t in _thai(m.group())]
        else:
            out.append((m.group(), False))
    return out


def _terms(text: str) -> list[str]:
    """Stemmed words without stopwords; Thai as it comes from _thai."""
    return [w if th else _stem(w) for w, th in _words(text) if th or w not in STOP]


def _thai_counts(text: str) -> tuple[Counter[str], Counter[str]]:
    """What _terms returns for a query, counted apart: (words, Thai character bigrams)."""
    words: Counter[str] = Counter()
    pairs: Counter[str] = Counter()
    for m in _WORD.finditer(unicodedata.normalize("NFC", text).lower()):
        w = m.group()
        if m.group(1):
            words.update(map(_word_term, _segment(w)))
            pairs.update([w[i : i + 2] for i in range(len(w) - 1)] or [w])
        elif w not in STOP:
            words[_stem(w)] += 1
    return words, pairs


def _grams(text: str) -> list[str]:
    """Character 4-grams of each padded non-stopword ("#word#"). Thai is skipped: a query
    with Thai never uses these grams, so a Thai corpus is segmented once, not twice."""
    out: list[str] = []
    for m in _WORD.finditer(unicodedata.normalize("NFC", text).lower()):
        w = m.group()
        if not m.group(1) and w not in STOP:
            s = f"#{w}#"
            out += [s[i : i + 4] for i in range(len(s) - 3)] or [s]
    return out


_Also = dict[int, dict[int, float]]  # term id -> {term id that also counts as it: weight}


class _Field:
    """One analysis of every document: postings per term, and terms per document if asked."""

    def __init__(self, analyze: Callable[[str], list[str]], keep_docs: bool = False) -> None:
        self.analyze = analyze
        self.vocab: dict[str, int] = {}
        self.docs: list[array[int]] = []  # term id -> doc numbers
        self.tfs: list[array[int]] = []  # term id -> counts, aligned with docs
        self.dl: array[int] = array("i")  # doc number -> token count
        self.fwd: list[tuple[array[int], array[int]]] | None = [] if keep_docs else None
        self._norm: dict[tuple[float, float], list[float]] = {}  # (k1, b) -> norm per doc
        self._idf: list[float] | None = None

    def add(self, text: str) -> None:
        toks = self.analyze(text)
        d = len(self.dl)
        self.dl.append(len(toks))
        counts = Counter(toks)
        ids = array("i")
        for t, f in counts.items():
            i = self.vocab.get(t)
            if i is None:
                i = self.vocab[t] = len(self.docs)
                self.docs.append(array("i"))
                self.tfs.append(array("i"))
            self.docs[i].append(d)
            self.tfs[i].append(f)
            ids.append(i)
        if self.fwd is not None:
            self.fwd.append((ids, array("i", counts.values())))
        self._norm.clear()
        self._idf = None

    def query(self, text: str) -> dict[int, float]:
        """Term id -> count in the query, for the terms the documents have."""
        return {
            self.vocab[t]: float(f)
            for t, f in Counter(self.analyze(text)).items()
            if t in self.vocab
        }

    def idf(self) -> list[float]:
        """BM25 idf by term id, kept until the next add."""
        if self._idf is None:
            n = len(self.dl)
            self._idf = [math.log1p((n - len(p) + 0.5) / (len(p) + 0.5)) for p in self.docs]
        return self._idf

    def norms(self, k1: float, b: float) -> list[float]:
        """The length part of BM25 per document; the last NORM_CACHE settings are kept."""
        norm = self._norm.get((k1, b))
        if norm is None:
            if len(self._norm) >= NORM_CACHE:
                self._norm.pop(next(iter(self._norm)))
            avgdl = sum(self.dl) / len(self.dl) or 1.0
            norm = self._norm[k1, b] = [k1 * (1 - b + b * n / avgdl) for n in self.dl]
        return norm

    def bm25(
        self,
        q: dict[int, float],
        k1: float = K1,
        b: float = B,
        power: float = 1.0,
        also: _Also | None = None,
    ) -> tuple[list[float], set[int]]:
        """Scores of every document (a list by doc number) and the set that matched. idf is
        raised to ``power``. ``also`` maps a query term to {synonym or variant: weight}: the group is
        scored as one term, its counts added up at those weights, with the query term's idf."""
        norm = self.norms(k1, b)
        idf = self.idf()
        acc = [0.0] * len(self.dl)
        hit: set[int] = set()
        for i, qw in q.items():
            w = qw * idf[i] ** power * (k1 + 1)
            pool = also.get(i) if also else None
            if pool:
                tfs: dict[int, float] = dict(zip(self.docs[i], self.tfs[i], strict=True))
                for j, share in pool.items():
                    for d, f in zip(self.docs[j], self.tfs[j], strict=True):
                        tfs[d] = tfs.get(d, 0.0) + share * f
                hit.update(tfs)
                for d, tf in tfs.items():
                    acc[d] += w * tf / (tf + norm[d])
                continue
            docs = self.docs[i]
            hit.update(docs)
            for d, f in zip(docs, self.tfs[i], strict=True):
                acc[d] += w * f / (f + norm[d])
        return acc, hit

    def part(self, d: int, q: dict[int, float], k1: float, b: float, power: float) -> float:
        """What the terms ``q`` alone add to the bm25 score of one document."""
        norm, idf, out = self.norms(k1, b)[d], self.idf(), 0.0
        for i, qw in q.items():
            at = bisect_left(self.docs[i], d)
            if at < len(self.docs[i]) and self.docs[i][at] == d:
                f = self.tfs[i][at]
                out += qw * idf[i] ** power * (k1 + 1) * f / (f + norm)
        return out

    def variants(self, text: str) -> tuple[dict[int, float], _Also]:
        """``query(text)``, and the word families of its terms. A word the documents never use
        is replaced by its family or, if it has none here, by the words one typing slip away,
        counted in full. A word of the query is no other word's variant."""
        words = [(w if th else _stem(w), w) for w, th in _words(text) if th or w not in STOP]
        counts = Counter(t for t, _ in words)
        q: dict[int, float] = {}
        also: _Also = {}
        absent: list[tuple[list[int], int]] = []
        for t, w in dict(words).items():
            found = family(t, self.vocab)
            if t in self.vocab:
                q[self.vocab[t]] = float(counts[t])
            elif not found:
                found = near(w, t, self.vocab)
            ids = [self.vocab[v] for v in found if v not in counts]
            if ids and t in self.vocab:
                also[self.vocab[t]] = dict.fromkeys(ids, FAMILY_W)
            elif ids:
                absent.append((ids, counts[t]))
        for ids, f in absent:  # its most frequent variant stands in for it, and lends its idf
            head = max(ids, key=lambda i: len(self.docs[i]))
            if head not in q:
                q[head] = float(f)
                also[head] = {i: 1.0 for i in ids if i != head}
        return q, also

    def run(
        self, q: dict[int, float], k1: float = K1, b: float = B, also: _Also | None = None
    ) -> list[int]:
        if not q:
            return []
        acc, hit = self.bm25(q, k1, b, also=also)
        return _top(acc, hit, DEPTH)


def _top(acc: list[float], hit: set[int], k: int) -> list[int]:
    # sorted first: equal scores keep the order the documents were added in
    return heapq.nlargest(k, sorted(hit), key=acc.__getitem__)


class Index:
    """An in-memory search index over text chunks. Not safe to change while searching.

    ``k1`` and ``b`` are the BM25 settings; ``k1`` is 0.9 by default, or 0.6 for a query
    with Thai (a ``k1`` you pass applies to Thai queries too). ``fusion=False`` ranks a
    query without Thai by one BM25 run over stemmed words instead of fusing three runs: it
    searches such a query about 10 to 25 times faster, needs a third to half the memory and was
    slightly less accurate (see the README).

    ``variants=True`` lets an English query word also match words of its family that stemming
    leaves apart ("write" and "wrote") at a fifth of a match, and lets a word no document has be
    matched by its family or by the words one typing slip away. Thai queries are not changed.

    ``synonyms`` (Thai queries only; optional) maps a word to the words that may stand for it,
    each with a weight in (0, 1]: ``{"หมอ": {"แพทย์": 0.5}}``. A word and its synonyms count
    as one term. It needs pythainlp, and messages of more than 40 words leave it out."""

    def __init__(
        self,
        k1: float | None = None,
        b: float = B,
        fusion: bool = True,
        variants: bool = False,
        synonyms: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        if (k1 is not None and not 0 <= k1 < math.inf) or not 0 <= b <= 1:  # NaN fails too
            raise ValueError("need 0 <= k1 < inf and 0 <= b <= 1")
        self._synonyms = {
            _word_term(w): {_word_term(v): x for v, x in vs.items()}
            for w, vs in (synonyms or {}).items()
        }
        if not all(0 < x <= 1 for v in self._synonyms.values() for x in v.values()):
            raise ValueError("need 0 < synonym weight <= 1")
        self._k1 = K1 if k1 is None else float(k1)
        self._th_k1 = None if k1 is None else self._k1  # None: TH_K1
        self._b, self._fusion = float(b), bool(fusion)
        self._variants = bool(variants)
        self._ids: list[Hashable] = []
        self._words = _Field(_terms, keep_docs=self._fusion)
        self._grams = _Field(_grams)
        self._titles = _Field(_terms)
        self._title_of: list[str] = []  # lowercased: the Thai title rule, Session
        self._flags = bytearray()  # per document: _DIGIT_F | _DATE_F | ...
        self._counts: list[str] = []  # what follows each number of a document
        self._titled = False
        self._names: dict[str, dict[str, None]] = {}  # a title's own form -> titles
        self._forms: dict[str, dict[str, None]] = {}  # "class:" / "sound:" + a form -> titles
        self._named: set[str] = set()  # titles in the two tables

    def __len__(self) -> int:
        return len(self._ids)

    def add(
        self,
        docs: Sequence[str],
        ids: Sequence[Hashable],
        titles: Sequence[str] | None = None,
        lead: Sequence[bool] | None = None,
    ) -> None:
        """Add documents. ``ids`` are returned by search; ``titles`` (optional) are searched
        with the text and, for Thai queries, on their own and by the title rules as well.
        ``lead`` (optional) flags the first passage of each article, for ``lead_prior``."""
        titles = [""] * len(docs) if titles is None else titles
        lead = [False] * len(docs) if lead is None else [bool(x) for x in lead]
        if not len(docs) == len(ids) == len(titles) == len(lead):
            raise ValueError("docs, ids, titles and lead must have the same length")
        # all checked first: a bad one adds nothing
        for doc, title in zip(docs, titles, strict=True):
            if not isinstance(doc, str) or not isinstance(title, str):
                raise TypeError("docs and titles must be str")
        for doc, doc_id, title, first in zip(docs, ids, titles, lead, strict=True):
            text = to_document(f"{title} {doc}")
            self._ids.append(doc_id)
            self._words.add(text)
            if self._fusion:
                self._grams.add(text)
            title = to_document(title)
            self._titles.add(title)
            self._title_of.append(sys.intern(title.lower()))  # an article's passages share it
            self._titled = self._titled or bool(title)
            self._name(self._title_of[-1])
            flat = _SPACE.sub("", text)
            self._flags.append(
                (_DIGIT_F if _DIGIT.search(flat) else 0)
                | (_DATE_F if _DATE.search(flat) else 0)
                | (_LEAD_F if first else 0)
                | (_PLACE_F if _PLACE.search(text) else 0)
            )
            self._counts.append(_counted(text.lower()) if _THAI.search(text) else "")

    def _name(self, title: str) -> None:
        """Remember the forms a query may call this title by."""
        if title in self._named:
            return
        self._named.add(title)
        for key in _title_keys(title):
            if len(key) < TQ_MIN:
                continue
            self._names.setdefault(key, {})[title] = None
            for kind, form, least in ("class:", _bare(key), 1), ("sound:", _sound(key), 5):
                if len(form) >= least:
                    self._forms.setdefault(kind + form, {})[title] = None

    def _link(self, toks: list[str]) -> list[str]:
        """Titles that whole tokens of the query name in another form: a class noun added or
        dropped, or another spelling of the sound. Only the form that covers the most of the
        query (by idf, at least LINK_MIN of it) counts, and none when an exact title covers
        as much."""
        idf, vocab = self._words.idf(), self._words.vocab
        cost = []
        for t in toks:
            i = vocab.get(_word_term(t) if _THAI.search(t) else _stem(t))
            cost.append(0.0 if t in QWORDS else 8.0 if i is None else idf[i])  # 8: a rare word
        whole = sum(cost) or 1.0
        exact, best = 0.0, LINK_MIN
        found: dict[str, None] = {}
        for i in range(len(toks)):
            span, cover = "", 0.0
            for t, c in zip(toks[i : i + LINK_LEN], cost[i : i + LINK_LEN], strict=True):
                span += t
                cover += c / whole
                if span in self._names:
                    exact = max(exact, cover)
                    continue
                if len(span) < TQ_MIN or cover < best:
                    continue
                names = {
                    **self._forms.get("class:" + span, {}),
                    **self._names.get(_bare(span), {}),
                    **self._forms.get("sound:" + _sound(span), {}),
                }
                if names:
                    if cover > best:
                        best, found = cover, {}
                    found.update(names)
        return list(found) if best > exact else []

    def search(
        self,
        query: str,
        k: int = 10,
        history: Sequence[str] | None = None,
        lead_prior: float = 0.0,
    ) -> list[tuple[Hashable, float]]:
        """The ``k`` best documents for a chat message as ``(id, score)``, best first.
        ``history`` is the previous user messages, oldest first, as for ``to_query``.
        ``lead_prior`` (Thai queries only; opt-in, 0.1 was tuned on Thai Wikipedia) adds
        that fraction of the best score to documents added with ``lead`` set. The Thai rules
        read the message joined with its history, as ``to_query`` returns it."""
        if not 0 <= lead_prior < math.inf:  # written so that NaN fails too
            raise ValueError("need 0 <= lead_prior < inf")
        text = to_query(query, history=history)
        return [(self._ids[d], s) for d, s in self._rank(text, k, lead_prior)]

    def _rank(self, text: str, k: int, lead_prior: float = 0.0) -> list[tuple[int, float]]:
        """The ``k`` best doc numbers for a query that is already cleaned."""
        if not self._ids or k < 1:
            return []
        if _THAI.search(text):
            return self._thai_ranking(text, k, lead_prior)
        return self._ranking(text, k)

    def _ranking(self, text: str, k: int) -> list[tuple[int, float]]:
        also: _Also | None = None
        if self._variants:
            q, also = self._words.variants(text)
        else:
            q = self._words.query(text)
        if not self._fusion:
            if not q:
                return []
            acc, hit = self._words.bm25(q, self._k1, self._b, also=also)
            return [(d, acc[d]) for d in _top(acc, hit, k)]
        runs = [[], self._grams.run(self._grams.query(text), self._k1, self._b), []]
        if q:
            acc, hit = self._words.bm25(q, self._k1, self._b, also=also)
            top = _top(acc, hit, DEPTH)
            runs[0] = self._regularized(top, acc)
            runs[2] = self._feedback(q, acc, top, also)
        fused: dict[int, float] = {}
        for run in runs:
            for rank, d in enumerate(run):
                fused[d] = fused.get(d, 0.0) + 1.0 / (RRF_K + rank + 1)
        return heapq.nlargest(k, fused.items(), key=itemgetter(1))

    def _regularized(self, top: list[int], acc: list[float]) -> list[int]:
        """Score regularisation (Diaz 2005): each of the first REG_DEPTH documents moves
        toward the scores of its REG_KNN most similar ones (tf-idf cosine)."""
        head = top[:REG_DEPTH]
        f = self._words
        idf = f.idf()
        cols: dict[int, list[tuple[int, float]]] = {}  # term id -> (candidate, weight)
        for a, d in enumerate(head):
            ids, tfs = f.fwd[d]  # type: ignore[index]
            ws = [(1 + math.log(c)) * idf[i] for i, c in zip(ids, tfs, strict=True)]
            norm = math.sqrt(sum(w * w for w in ws)) + 1e-9
            for i, w in zip(ids, ws, strict=True):
                cols.setdefault(i, []).append((a, w / norm))
        m = len(head)
        sim = [[0.0] * m for _ in range(m)]
        for col in cols.values():  # term at a time: only pairs that share the term
            for x, (a, wa) in enumerate(col):
                row = sim[a]
                for b, wb in col[x + 1 :]:
                    row[b] += wa * wb
        for a in range(m):
            for b in range(a + 1, m):
                sim[b][a] = sim[a][b]
        sc = [acc[d] for d in head]
        lo = min(sc)
        span = max(sc) - lo or 1.0
        s = [(x - lo) / span for x in sc]
        new = []
        for a in range(m):
            row = sim[a]
            nb = sorted(range(m), key=row.__getitem__, reverse=True)[:REG_KNN]  # self: sim 0
            smooth = sum(row[b] * s[b] for b in nb) / (sum(row[b] for b in nb) + 1e-9)
            new.append((1 - REG_ALPHA) * s[a] + REG_ALPHA * smooth)
        order = sorted(range(m), key=lambda a: -new[a])
        return [head[a] for a in order] + top[REG_DEPTH:]

    def _feedback(
        self,
        q: dict[int, float],
        acc: list[float],
        top: list[int],
        also: _Also | None = None,
    ) -> list[int]:
        """RM3: add the FB_TERMS likeliest terms of the first FB_DOCS documents, search again."""
        f = self._words
        docs = top[:FB_DOCS]
        w = [math.exp(acc[d] - acc[docs[0]]) for d in docs]
        z = sum(w)
        rel: dict[int, float] = {}
        for d, wd in zip(docs, w, strict=True):
            ids, tfs = f.fwd[d]  # type: ignore[index]
            n = f.dl[d] or 1
            for i, c in zip(ids, tfs, strict=True):
                rel[i] = rel.get(i, 0.0) + wd / z * c / n
        expand: dict[int, float] = {}
        # what Counter.most_common does, so ties keep their order
        for i, v in heapq.nlargest(FB_TERMS * 3, rel.items(), key=itemgetter(1)):
            if len(f.docs[i]) > 0.5 * len(f.dl):  # in most documents: a stopword here
                continue
            expand[i] = v
            if len(expand) >= FB_TERMS:
                break
        ze, zq = sum(expand.values()) or 1.0, sum(q.values()) or 1.0
        q2 = {i: FB_LAM * v / zq for i, v in q.items()}
        for i, v in expand.items():
            q2[i] = q2.get(i, 0.0) + (1 - FB_LAM) * v / ze
        return f.run(q2, self._k1, self._b, also)

    def _pooled(
        self, field: _Field, terms: dict[str, float], words: Counter[str]
    ) -> tuple[dict[int, float], _Also]:
        """The query for one field: term id -> weight, and the synonyms of its words. A word
        the field does not have is stood in for by its closest synonym."""
        vocab = field.vocab
        q = {vocab[t]: w for t, w in terms.items() if t in vocab}
        also: _Also = {}
        for t in words:
            pool = {vocab[v]: x for v, x in self._synonyms.get(t, {}).items() if v in vocab}
            if not pool:
                continue
            i = vocab.get(t)
            if i is None:
                i = max(pool, key=pool.__getitem__)
                q[i] = q.get(i, 0.0) + terms[t] * pool[i]
            pool.pop(i, None)
            also.setdefault(i, {}).update(pool)
        return q, also

    def _thai_ranking(self, text: str, k: int, lead_prior: float) -> list[tuple[int, float]]:
        words, pairs = _thai_counts(_strip_qwords(text))
        if not any(t in self._words.vocab or t in self._synonyms for t in words + pairs):
            words, pairs = _thai_counts(text)  # nothing but question words: search with them
        n = words.total() if _thai_segmenter() else 0  # no words without pythainlp
        y = 1 - (LONG_N / n) ** 2 if n > LONG_N else 0.0
        if y:  # a long message: a word asked thirty times is not thirty times the question
            terms = {t: (QTF_K + 1) * c / (QTF_K + c) for t, c in words.items()}
            # faint pairs are too weak to matter, and most of the work
            for t, c in pairs.items() if 1 - y >= PAIR_MIN else ():
                terms[t] = terms.get(t, 0.0) + (1 - y) * (QTF_K + 1) * c / (QTF_K + c)
        else:
            terms = {t: float(c) for t, c in (words + pairs).items()}
        lower = text.lower()
        toks = _tokens(_QPUNCT.sub(" ", lower))
        linked = self._link(toks) if self._titled else []
        for name in linked[:LINK_MAX]:  # search with the title's own spelling too
            for t in dict.fromkeys(_terms(_PAREN.sub("", name))):  # not a set: same sum every run
                if t in words or t in pairs:
                    continue
                terms[t] = terms.get(t, 0.0) + LINK_W / min(len(linked), LINK_MAX)
        power = 1 + LONG_IDF * y
        k1 = TH_K1 + LONG_K1 * y if self._th_k1 is None else self._th_k1
        asked = words if n <= SYN_MAX else Counter[str]()
        q, also = self._pooled(self._words, terms, asked)
        tq, talso = self._pooled(self._titles, terms, asked)
        if not q and not tq:
            return []
        acc, hit = self._words.bm25(q, k1, self._b, power, also)
        if tq:
            tacc, thit = self._titles.bm25(tq, self._k1, TITLE_B, power, talso)
            for d in thit:
                acc[d] += TITLE_W * tacc[d]
            hit |= thit
        top = _top(acc, hit, max(k, RERANK_DEPTH))
        if not top or not (self._titled or lead_prior):
            return [(d, acc[d]) for d in top[:k]]
        head = top[:RERANK_DEPTH]
        asks = _DATE_F if _WHEN_Q.search(lower) else _DIGIT_F if _NUM_Q.search(lower) else 0
        count, where = _count_asked(lower), bool(_WHERE_Q.search(lower))
        q_flat, edges = "".join(toks), set(accumulate(map(len, toks), initial=0))
        unit = acc[head[0]]  # bonuses are fractions of the best score: the tail keeps its order
        articles: dict[str, list[int]] = {}  # title in the query -> its passages
        for d in head:
            x = lead_prior if self._flags[d] & _LEAD_F else 0.0
            if self._titled:
                title = self._title_of[d]
                if _title_in(title, q_flat, edges):
                    articles.setdefault(title, []).append(d)
                    x += TQ_W
                elif title in linked:
                    x += TQ_W
                x += ATYPE_W if self._flags[d] & asks else 0.0
                x += COUNT_W if count and count.search(self._counts[d]) else 0.0
                x += PLACE_W if where and self._flags[d] & _PLACE_F else 0.0
            acc[d] += x * unit
        # The title is what the question is about, the rest is what it asks. A passage that
        # repeats the title does not answer better than its neighbours, so they share its credit.
        for title, passages in articles.items():
            ids = {self._words.vocab.get(t) for t in _terms(_PAREN.sub("", title))}
            about = {i: w for i, w in q.items() if i in ids}
            got = [self._words.part(d, about, k1, self._b, power) for d in passages]
            for d, x in zip(passages, got, strict=True):
                acc[d] += TOPIC_W * (max(got) - x)
        head.sort(key=acc.__getitem__, reverse=True)  # stable: ties keep BM25 order
        return [(d, acc[d]) for d in (head + top[RERANK_DEPTH:])[:k]]


class Session:
    """One conversation over an :class:`Index`: it keeps the user's earlier messages and the
    title of the previous answer's best document.

    A message goes through ``to_query`` with the earlier messages, as ``Index.search`` with
    ``history`` does. When that carries earlier turns in (the query differs from
    ``to_query(message)`` alone) and the previous search's best document has a title, the
    message is added once more and then that title: the conversation's topic stays in the
    query without drowning the message. Otherwise it ranks as ``Index.search`` would, so it
    adds nothing on documents added without titles. A Thai title sends an English follow-up
    down the Thai path. Picked and measured on English conversations (TopiOCQA); not
    measured on Thai ones."""

    def __init__(self, index: Index) -> None:
        self._index = index
        self._history: list[str] = []
        self._title = ""

    def reset(self) -> None:
        """Forget the conversation, to start a new one."""
        self._history.clear()
        self._title = ""

    def search(self, message: str, k: int = 10) -> list[tuple[Hashable, float]]:
        """The ``k`` best documents for the next user message as ``(id, score)``, best first.
        The message is kept even when nothing is returned; then no title is carried."""
        text = to_query(message, history=self._history)
        alone = to_query(message)
        if self._title and text != alone:
            text = f"{text} {alone} {self._title}"
        ix = self._index
        ranked = ix._rank(text, k)  # not search(): to_query again could drop title words
        self._history.append(message)
        self._title = ix._title_of[ranked[0][0]] if ranked else ""
        return [(ix._ids[d], s) for d, s in ranked]
