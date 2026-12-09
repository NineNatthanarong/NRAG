"""bm25 / tfidf pseudo-embedders: tokenizer, and scores checked against brute force."""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from lexical import LexicalIndex, tokenize  # noqa: E402


def test_latin_splits_on_word_chars_lowercased_and_nfc():
    assert tokenize("Hello, WORLD-42 café!") == ["hello", "world", "42", "café"]


def test_thai_runs_become_overlapping_bigrams():
    assert tokenize("ราคา") == ["รา", "าค", "คา"]
    assert tokenize("กิน") == ["กิ", "ิน"]          # combining vowels stay inside the run


def test_thai_and_latin_never_glue_together():
    assert tokenize("APIราคา") == ["api", "รา", "าค", "คา"]
    assert tokenize("ก x") == ["ก", "x"]            # a one-letter Thai run is its own token


DOCS = ["the cat sat on the mat", "a dog sat on a log", "cats and dogs and cats",
        "mat mat mat weaving", "ราคาบัตรเครดิต", "", "the the the the"]
QUERIES = ["cat on mat", "dog dog", "ราคาบัตร", "unknownword", "the cat"]


def _bm25(docs, q, k1=0.9, b=0.4):
    toks = [Counter(tokenize(d)) for d in docs]
    n, avg = len(docs), sum(sum(t.values()) for t in toks) / len(docs)
    out = []
    for t in toks:
        dl, s = sum(t.values()), 0.0
        for term, qtf in Counter(tokenize(q)).items():
            df = sum(term in x for x in toks)
            if t[term]:
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                s += qtf * idf * t[term] * (k1 + 1) / (t[term] + k1 * (1 - b + b * dl / avg))
        out.append(s)
    return out


def _tfidf(docs, q):
    toks = [Counter(tokenize(d)) for d in docs]
    n = len(docs)
    idf = {w: math.log((1 + n) / (1 + sum(w in x for x in toks))) + 1 for t in toks for w in t}

    def vec(c):
        v = {w: (1 + math.log(f)) * idf[w] for w, f in c.items() if w in idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    qv = vec(Counter(tokenize(q)))
    return [sum(qv[w] * x for w, x in vec(t).items() if w in qv) for t in toks]


@pytest.mark.parametrize("kind, ref", [("bm25", _bm25), ("tfidf", _tfidf)])
def test_scores_match_brute_force(kind, ref):
    index = LexicalIndex(kind, DOCS)
    for q in QUERIES:
        want = {i: s for i, s in enumerate(ref(DOCS, q)) if s > 0}
        got = dict(index.search(q, k=100))
        assert got.keys() == want.keys(), q
        for i in want:
            assert got[i] == pytest.approx(want[i], rel=1e-5), (q, i)


@pytest.mark.parametrize("kind", ["bm25", "tfidf"])
def test_a_run_keeps_the_top_k_best_first_and_never_pads_with_zero_scores(kind):
    index = LexicalIndex(kind, DOCS)
    hits = index.search("the cat on the mat", k=2)
    full = index.search("the cat on the mat", k=100)
    assert hits == full[:2] and all(s > 0 for _, s in full)
    assert len(full) < len(DOCS)


def test_run_scores_with_the_shared_metrics():
    ids = [f"d{i}" for i in range(len(DOCS))]
    m = LexicalIndex("bm25", DOCS).run(["dog", "weaving"], ids, ["q1", "q2"],
                                        {"q1": {"d1": 1}, "q2": {"d3": 1}})
    assert m["ndcg@10"] == pytest.approx(1.0) and m["recall@100"] == pytest.approx(1.0)
