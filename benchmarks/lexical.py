"""Lexical retrievers used as pseudo-embedders by clean_bench: ``bm25`` and ``tfidf``.

numpy + stdlib only. An inverted index is built once per corpus; a query scores only the
postings of its own terms. Tokens: NFC text lowercased; a run of Thai letters
(U+0E00-U+0E7F) becomes overlapping character bigrams (a one-letter run stays a unigram);
everything else is ``\\w+`` tokens. Nothing here imports ``nrag``.

- bm25: k1=0.9, b=0.4 (the Anserini BEIR defaults), Lucene's non-negative idf, query terms
  weighted by how often they occur in the query.
- tfidf: sublinear tf (1 + log tf) x smoothed idf (log((1+N)/(1+df)) + 1), both sides
  L2-normalised, scored by cosine: scikit-learn's TfidfVectorizer with sublinear_tf=True
  (its default is False) and otherwise its defaults.
"""

from __future__ import annotations

import math
import re
import unicodedata
from array import array
from collections import Counter

import numpy as np
from bench_common import METRICS
from ir_metrics import evaluate_run

LEXICAL = ("bm25", "tfidf")
K1, B = 0.9, 0.4
_TOKEN = re.compile(r"([฀-๿]+)|[^\W฀-๿]+")


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for m in _TOKEN.finditer(unicodedata.normalize("NFC", text).lower()):
        s = m.group()
        if m.group(1) and len(s) > 1:
            out += [s[i:i + 2] for i in range(len(s) - 1)]
        else:
            out.append(s)
    return out


class LexicalIndex:
    def __init__(self, kind: str, texts: list[str]):
        if kind not in LEXICAL:
            raise ValueError(f"kind must be one of {LEXICAL}, got {kind!r}")
        self.kind = kind
        self.vocab: dict[str, int] = {}
        terms, docs, tfs = array("i"), array("i"), array("f")
        lens = np.zeros(len(texts))
        for d, text in enumerate(texts):
            c = Counter(tokenize(text))
            lens[d] = sum(c.values())
            terms.extend(self.vocab.setdefault(t, len(self.vocab)) for t in c)
            tfs.extend(c.values())
            docs.extend([d] * len(c))
        terms_a = np.frombuffer(terms, dtype=np.int32)
        order = np.argsort(terms_a, kind="stable")
        self.docs = np.frombuffer(docs, dtype=np.int32)[order]
        tf = np.frombuffer(tfs, dtype=np.float32)[order].astype(np.float64)
        n, df = len(texts), np.bincount(terms_a, minlength=len(self.vocab))
        self.offsets = np.concatenate([[0], np.cumsum(df)])
        term_of = np.repeat(np.arange(len(df)), df)
        if kind == "bm25":
            self.idf = np.log1p((n - df + 0.5) / (df + 0.5))
            norm = K1 * (1 - B + B * lens[self.docs] / (lens.mean() or 1.0))
            w = self.idf[term_of] * tf * (K1 + 1) / (tf + norm)
        else:
            self.idf = np.log((1 + n) / (1 + df)) + 1
            w = (1 + np.log(tf)) * self.idf[term_of]
            w /= np.sqrt(np.bincount(self.docs, weights=w * w, minlength=n))[self.docs]
        self.weights = w.astype(np.float32)
        self.n = n

    def search(self, query: str, k: int = 100) -> list[tuple[int, float]]:
        """Top ``k`` (doc index, score), best first; documents sharing no term are left out."""
        q = [(self.vocab[t], f) for t, f in Counter(tokenize(query)).items() if t in self.vocab]
        if not q:
            return []
        if self.kind == "bm25":
            qw = [float(f) for _, f in q]
        else:
            qw = [(1 + math.log(f)) * self.idf[t] for t, f in q]
            norm = math.sqrt(sum(x * x for x in qw))
            qw = [x / norm for x in qw]
        scores = np.zeros(self.n)
        for (t, _), w in zip(q, qw, strict=True):
            s, e = self.offsets[t], self.offsets[t + 1]
            scores[self.docs[s:e]] += w * self.weights[s:e]  # one posting per doc: no np.add.at
        hit = np.flatnonzero(scores > 0)
        if len(hit) > k:
            hit = hit[np.argpartition(-scores[hit], k - 1)[:k]]
        hit = hit[np.argsort(-scores[hit], kind="stable")]
        return [(int(i), float(scores[i])) for i in hit]

    def run(self, q_texts: list[str], doc_ids: list[str], qids: list[str], qrels,
            k: int = 100) -> dict:
        """Retrieve every query and score the run with ``METRICS`` (like ``dense_run``)."""
        run = {qid: {doc_ids[i]: s for i, s in self.search(t, k)}
               for qid, t in zip(qids, q_texts, strict=True)}
        return evaluate_run(qrels, run, METRICS)
