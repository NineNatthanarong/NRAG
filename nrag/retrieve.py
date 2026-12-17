"""Model-free retrieval: search your chunks with BM25, the query cleaned by ``to_query``.

    from nrag.retrieve import Index, Session

    index = Index()
    index.add(chunks, ids)                                   # titles=... optional
    hits = index.search(message, k=5, history=earlier_user_messages)   # [(id, score), ...]

    chat = Session(index)              # or let it keep the conversation (uses titles)
    hits = chat.search(message, k=5)   # chat.reset() for a new one

No model, no network, standard library only. Documents go through ``to_document``,
queries through ``to_query``. A query without Thai is ranked by reciprocal-rank fusion
of three BM25 runs: Snowball-stemmed words re-scored by score regularisation, character
4-grams (typos, word variants), and stemmed words expanded by RM3 feedback. A query with
Thai is ranked by BM25 over Thai words and character bigrams plus a title boost. Thai
words come from pythainlp's dictionary segmenter when it is installed
(``pip install nrag[thai]``); without it Thai is matched by character bigrams alone.
The settings were picked on tuning splits of SciFact, NFCorpus, FiQA and MIRACL-th.
"""

from __future__ import annotations

import heapq
import math
import re
import unicodedata
from array import array
from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from functools import lru_cache
from operator import itemgetter

from ._snowball import EnglishStemmer
from .cleaner import to_document, to_query

# Lucene's English stop set: small on purpose, idf takes care of the rest.
STOP = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their "  # noqa: SIM905
    "then there these they this to was will with".split()
)
_WORD = re.compile(r"([\u0e00-\u0e7f]+)|[^\W\u0e00-\u0e7f]+")  # a Thai run, or a word
_THAI = re.compile(r"[\u0e00-\u0e7f]")

K1, B = 0.9, 0.75  # BM25
DEPTH = 1000  # documents per run before fusion
RRF_K = 60
REG_DEPTH, REG_ALPHA, REG_KNN = 100, 0.3, 10  # score regularisation
FB_DOCS, FB_TERMS, FB_LAM = 10, 10, 0.7  # RM3
TITLE_W = 0.3  # Thai: title-only BM25 added at this weight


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


def _thai(run: str) -> list[str]:
    """A Thai run as dictionary words (if pythainlp is installed) plus character bigrams."""
    grams = [run[i : i + 2] for i in range(len(run) - 1)] or [run]
    seg = _thai_segmenter()
    if seg is None:
        return grams
    return [w for w in seg(run, engine="newmm", keep_whitespace=False) if w.strip()] + grams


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

    def bm25(
        self, q: dict[int, float], k1: float = K1, b: float = B
    ) -> tuple[list[float], set[int]]:
        """Scores of every document (a list by doc number) and the set that matched."""
        norm = self._norm.get((k1, b))
        if norm is None:
            avgdl = sum(self.dl) / len(self.dl) or 1.0
            norm = self._norm[k1, b] = [k1 * (1 - b + b * n / avgdl) for n in self.dl]
        idf = self.idf()
        acc = [0.0] * len(self.dl)
        hit: set[int] = set()
        for i, qw in q.items():
            w = qw * idf[i] * (k1 + 1)
            docs = self.docs[i]
            hit.update(docs)
            for d, f in zip(docs, self.tfs[i], strict=True):
                acc[d] += w * f / (f + norm[d])
        return acc, hit

    def run(self, q: dict[int, float], k1: float = K1, b: float = B) -> list[int]:
        if not q:
            return []
        acc, hit = self.bm25(q, k1, b)
        return _top(acc, hit, DEPTH)


def _top(acc: list[float], hit: set[int], k: int) -> list[int]:
    # sorted first: equal scores keep the order the documents were added in
    return heapq.nlargest(k, sorted(hit), key=acc.__getitem__)


class Index:
    """An in-memory search index over text chunks. Not safe to change while searching.

    ``k1`` and ``b`` are the BM25 settings. ``fusion=False`` ranks a query without Thai by
    one BM25 run over stemmed words instead of fusing three runs: it searches several
    times faster, needs less memory and was slightly less accurate (see the README)."""

    def __init__(self, k1: float = K1, b: float = B, fusion: bool = True) -> None:
        if not k1 >= 0 or not 0 <= b <= 1:  # written so that NaN fails too
            raise ValueError("need k1 >= 0 and 0 <= b <= 1")
        self._k1, self._b, self._fusion = float(k1), float(b), bool(fusion)
        self._ids: list[Hashable] = []
        self._words = _Field(_terms, keep_docs=self._fusion)
        self._grams = _Field(_grams)
        self._titles = _Field(_terms)
        self._title_text: list[str] = []  # doc number -> its title after to_document

    def __len__(self) -> int:
        return len(self._ids)

    def add(
        self, docs: Sequence[str], ids: Sequence[Hashable], titles: Sequence[str] | None = None
    ) -> None:
        """Add documents. ``ids`` are returned by search; ``titles`` (optional) are searched
        with the text and, for Thai queries, on their own as well."""
        titles = [""] * len(docs) if titles is None else titles
        if not len(docs) == len(ids) == len(titles):
            raise ValueError("docs, ids and titles must have the same length")
        # all checked first: a bad one adds nothing
        for doc, title in zip(docs, titles, strict=True):
            if not isinstance(doc, str) or not isinstance(title, str):
                raise TypeError("docs and titles must be str")
        for doc, doc_id, title in zip(docs, ids, titles, strict=True):
            text = to_document(f"{title} {doc}")
            self._ids.append(doc_id)
            self._words.add(text)
            if self._fusion:
                self._grams.add(text)
            title = to_document(title)
            self._titles.add(title)
            self._title_text.append(title)

    def search(
        self, query: str, k: int = 10, history: Sequence[str] | None = None
    ) -> list[tuple[Hashable, float]]:
        """The ``k`` best documents for a chat message as ``(id, score)``, best first.
        ``history`` is the previous user messages, oldest first, as for ``to_query``."""
        return [(self._ids[d], s) for d, s in self._rank(to_query(query, history=history), k)]

    def _rank(self, text: str, k: int) -> list[tuple[int, float]]:
        """The ``k`` best doc numbers for a query that is already cleaned."""
        if not self._ids or k < 1:
            return []
        return self._thai_ranking(text, k) if _THAI.search(text) else self._ranking(text, k)

    def _ranking(self, text: str, k: int) -> list[tuple[int, float]]:
        q = self._words.query(text)
        if not self._fusion:
            if not q:
                return []
            acc, hit = self._words.bm25(q, self._k1, self._b)
            return [(d, acc[d]) for d in _top(acc, hit, k)]
        runs = [[], self._grams.run(self._grams.query(text), self._k1, self._b), []]
        if q:
            acc, hit = self._words.bm25(q, self._k1, self._b)
            top = _top(acc, hit, DEPTH)
            runs[0] = self._regularized(top, acc)
            runs[2] = self._feedback(q, acc, top)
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

    def _feedback(self, q: dict[int, float], acc: list[float], top: list[int]) -> list[int]:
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
        return f.run(q2, self._k1, self._b)

    def _thai_ranking(self, text: str, k: int) -> list[tuple[int, float]]:
        q = self._words.query(text)
        if not q:
            return []
        acc, hit = self._words.bm25(q, self._k1, self._b)
        tq = self._titles.query(text)
        if tq:
            tacc, thit = self._titles.bm25(tq, self._k1, 0.0)
            for d in thit:
                acc[d] += TITLE_W * tacc[d]
            hit |= thit
        return [(d, acc[d]) for d in _top(acc, hit, k)]


class Session:
    """One conversation over an :class:`Index`: it keeps the user's earlier messages and the
    title of the previous answer's best document.

    A message goes through ``to_query`` with the earlier messages, as ``Index.search`` with
    ``history`` does. When that carries earlier turns in (the query differs from
    ``to_query(message)`` alone) and the previous search's best document has a title, the
    message is added once more and then that title: the conversation's topic stays in the
    query without drowning the message. Otherwise it ranks as ``Index.search`` would, so it
    adds nothing on documents added without titles. Picked and measured on English
    conversations (TopiOCQA); not measured on Thai ones."""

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
        self._title = ix._title_text[ranked[0][0]] if ranked else ""
        return [(ix._ids[d], s) for d, s in ranked]
