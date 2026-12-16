"""variant_bench.main on a tiny fake dataset: lexical arms, and dense with a fake OpenRouter."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
httpx = pytest.importorskip("httpx")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import bench_common  # noqa: E402
import variant_bench  # noqa: E402

N = 40
QUERIES = {f"q{i}": f"what is the effect of compound {i} on cells" for i in range(N)}
CORPUS = {
    f"d{i}": {"title": f"compound {i}", "text": f"compound {i} changes cells"} for i in range(N)
}
QRELS = {f"q{i}": {f"d{i}": 1} for i in range(N)}
TE3 = "openai/text-embedding-3-small"


class Resp:
    status_code, headers, text = 200, {}, "ok"

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


class Fake:
    sent: list = []

    def __init__(self, *a, **k):
        pass

    def post(self, url, headers=None, json=None):
        Fake.sent.append(json["input"])
        return Resp(
            {
                "data": [
                    {"embedding": [float(len(t)), float(sum(map(ord, t)) % 101), 1.0]}
                    for t in json["input"]
                ],
                "usage": {"cost": 0.0001},
            }
        )

    def close(self):
        pass


@pytest.fixture
def vb(tmp_path, monkeypatch, capsys):
    """``vb(*argv)`` runs main() and returns {(dataset, model, noise): {column: cell}}."""
    Fake.sent = []
    monkeypatch.setattr(httpx, "Client", Fake)
    monkeypatch.setattr(variant_bench, "load", lambda *a: (CORPUS, QUERIES, QRELS))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def run(*argv, code=0):
        capsys.readouterr()
        assert variant_bench.main(["--cache", str(tmp_path / "cache"), *argv]) == code
        lines = capsys.readouterr().out.splitlines()
        head = next((ln for ln in lines if ln.startswith("| dataset")), "")
        cols = [h.strip() for h in head.split("|")]
        return {
            tuple(c[1:4]): dict(zip(cols, c, strict=False))
            for ln in lines
            if ln.startswith("| ") and not ln.startswith(("| dataset", "|---"))
            for c in [[x.strip() for x in ln.split("|")]]
        }

    return run


def test_an_identity_variant_changes_nothing_and_says_so(vb):
    rows = vb("--datasets", "scifact", "--models", "bm25", "tfidf", "--variant", "builtins:str")
    assert set(rows) == {("scifact", m, "medium") for m in ("bm25", "tfidf")}
    r = rows["scifact", "bm25", "medium"]
    assert r["variant(noisy)"] == r["noisy"] and r["variant(raw)"] == r["raw"]
    assert r["changed noisy / raw"] == "0% / 0%" and float(r["harm"]) == 0
    assert r["variant(raw)−raw (95% CI)"] == "+0.0000 [+0.0000, +0.0000]"
    # the baseline is nrag.to_query: variant−baseline on noisy is noisy − to_query(noisy)
    point = float(r["variant(noisy)−baseline(noisy) (95% CI)"].split()[0])
    assert point == pytest.approx(float(r["noisy"]) - float(r["baseline(noisy)"]), abs=1e-4)


def test_noise_types_add_one_row_each(vb):
    rows = vb(
        "--datasets",
        "scifact",
        "--models",
        "bm25",
        "--noise-types",
        "greeting",
        "elongation",
        "--baseline",
        "builtins:str",
    )
    assert set(rows) == {("scifact", "bm25", n) for n in ("medium", "greeting", "elongation")}
    assert all(r["raw"] == rows["scifact", "bm25", "medium"]["raw"] for r in rows.values())


def test_a_gap_on_min_gap_gets_a_recovery_as_the_gates_judge_it(vb, monkeypatch):
    raw = list(QUERIES.values())
    monkeypatch.setattr(variant_bench, "lexical_run", lambda index, ts, *a: ts)

    def per_query(qrels, ts):  # nDCG 0.15 vs 0.14 over 100
        return {f"q{i}": float(i < (15 if ts == raw else 14)) for i in range(100)}

    monkeypatch.setattr(variant_bench, "per_query", per_query)
    r = vb("--datasets", "scifact", "--models", "bm25", "--variant", "builtins:str")
    assert r["scifact", "bm25", "medium"]["recovery"] == "0%"  # 0.15 - 0.14 < 0.01 in floats


def test_a_callable_spec_must_name_a_callable():
    assert variant_bench.load_callable("nrag:to_query").__name__ == "to_query"
    for bad in ("nrag", "nrag:no_such_thing", "nrag:__version__"):
        with pytest.raises(SystemExit):
            variant_bench.load_callable(bad)


def _cache_corpus(tmp_path, model=TE3):
    texts = [
        bench_common.PREFIXES.get(model, ("", ""))[1] + variant_bench.doc_text(CORPUS[d])
        for d in CORPUS
    ]
    bench_common.embed_docs(
        model, texts, key="k", cache=tmp_path / "cache", dataset="scifact", cost_cap=1.0
    )
    Fake.sent = []


def test_dense_models_embed_queries_only_against_the_cached_corpus(vb, tmp_path, monkeypatch):
    _cache_corpus(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    rows = vb("--datasets", "scifact", "--models", TE3, "--noise-types", "trailing")
    assert set(rows) == {("scifact", TE3, "medium"), ("scifact", TE3, "trailing")}
    docs = {variant_bench.doc_text(d) for d in CORPUS.values()}
    sent = [t for b in Fake.sent for t in b]
    assert sent and not docs & set(sent) and set(QUERIES.values()) <= set(sent)
    assert len(sent) == len(set(sent))  # each distinct query text paid once
    before = len(Fake.sent)
    vb("--datasets", "scifact", "--models", TE3, "--noise-types", "trailing")
    assert len(Fake.sent) == before  # a re-run is free


def test_a_corpus_not_cached_is_skipped_never_embedded(vb, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert set(vb("--datasets", "scifact", "--models", TE3, "bm25")) == {
        ("scifact", "bm25", "medium")
    }
    assert Fake.sent == []


def test_dense_needs_a_key_and_spends_under_the_cap(vb, tmp_path, monkeypatch):
    _cache_corpus(tmp_path)
    vb("--datasets", "scifact", "--models", TE3, code=2)
    assert Fake.sent == []
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    with pytest.raises(RuntimeError, match="cost cap"):
        vb("--datasets", "scifact", "--models", TE3, "--cost-cap", "0.00015")
    assert len(Fake.sent) == 2  # $0.0001 each: the one that crosses the cap is last


def _clean_bench_phase0(tmp_path, monkeypatch, *argv):
    import clean_bench

    monkeypatch.setattr(clean_bench, "load", lambda *a: (CORPUS, QUERIES, QRELS))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "clean_bench.py",
            "--phase",
            "0",
            "--datasets",
            "scifact",
            "--models",
            TE3,
            "--levels",
            "medium",
            "--cache",
            str(tmp_path / "cache"),
            "--results",
            str(tmp_path / "cb.jsonl"),
            *argv,
        ],
    )
    assert clean_bench.main() == 0
    Fake.sent = []


def test_dense_raw_and_noisy_are_clean_bench_s_own_cached_vectors(vb, tmp_path, monkeypatch):
    _clean_bench_phase0(tmp_path, monkeypatch, "--noise-types", "trailing")
    q_files = {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*_q_*")}
    assert q_files
    rows = vb(
        "--datasets",
        "scifact",
        "--models",
        TE3,
        "--noise-types",
        "trailing",
        "--variant",
        "builtins:str",
        "--baseline",
        "builtins:str",
    )
    assert set(rows) == {("scifact", TE3, "medium"), ("scifact", TE3, "trailing")}
    assert Fake.sent == []  # nothing clean_bench embedded is paid again
    # another query set never rewrites clean_bench's cache: it is only read
    monkeypatch.setattr(
        variant_bench, "load", lambda *a: (CORPUS, dict(list(QUERIES.items())[:30]), QRELS)
    )
    vb("--datasets", "scifact", "--models", TE3, "--noise-types", "trailing")
    assert Fake.sent
    assert {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*_q_*")} == q_files
