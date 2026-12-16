"""clean_bench.main end to end on a tiny fake dataset, with a fake OpenRouter (no network)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
httpx = pytest.importorskip("httpx")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import clean_bench  # noqa: E402

N = 40
QUERIES = {f"q{i}": f"what is the effect of compound {i} on cells" for i in range(N)}
CORPUS = {
    f"d{i}": {"title": f"compound {i}", "text": f"compound {i} changes cells"} for i in range(N)
}
QRELS = {f"q{i}": {f"d{i}": 1} for i in range(N)}
TE3 = "openai/text-embedding-3-small"


def vec(t):
    return [float(len(t)), float(sum(map(ord, t)) % 101), 1.0]


class Resp:
    status_code, headers, text = 200, {}, "ok"

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


class Fake:
    """Stands in for httpx.Client; ``sent`` records every request's input texts."""

    sent: list = []

    def __init__(self, *a, **k):
        pass

    def post(self, url, headers=None, json=None):
        Fake.sent.append(json["input"])
        return Resp(
            {"data": [{"embedding": vec(t)} for t in json["input"]], "usage": {"cost": 0.0001}}
        )

    def close(self):
        pass


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """``bench(*argv)`` runs main() and returns how many embedding requests it made."""
    Fake.sent = []
    monkeypatch.setattr(httpx, "Client", Fake)
    monkeypatch.setattr(clean_bench, "load", lambda *a: (CORPUS, QUERIES, QRELS))
    monkeypatch.setattr(clean_bench, "RESULTS_JSONL", tmp_path / "results.jsonl")
    monkeypatch.setattr(clean_bench, "RESULTS_MD", tmp_path / "results.md")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # --dry-run sets it: restored at teardown

    def run(*argv):
        monkeypatch.setattr(
            sys, "argv", ["clean_bench.py", "--cache", str(tmp_path / "cache"), *argv]
        )
        before = len(Fake.sent)
        assert clean_bench.main() == 0
        return len(Fake.sent) - before

    run.rows = lambda: [
        json.loads(x) for x in (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return run


def test_a_blank_key_is_refused_before_any_work(bench, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", " \r\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "clean_bench.py",
            "--phase",
            "0",
            "--datasets",
            "scifact",
            "--cache",
            str(tmp_path / "cache"),
        ],
    )
    assert clean_bench.main() == 2 and Fake.sent == []


def test_the_cap_is_one_budget_for_the_whole_run(bench, monkeypatch, tmp_path):
    # every request costs $0.0001: the corpus and raw arm fit $0.00025, the next arm does not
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
            "--cost-cap",
            "0.00025",
            "--cache",
            str(tmp_path / "cache"),
        ],
    )
    with pytest.raises(RuntimeError, match="cost cap"):
        clean_bench.main()
    assert len(Fake.sent) == 3


def test_rows_carry_the_noise_and_cleaner_they_came_from(bench, monkeypatch, capsys):
    bench("--phase", "2")
    rows = bench.rows()
    for r in rows:
        assert ("noiser" in r) == (r["level"] is not None)
        assert ("cleaner" in r) == r["arm"].startswith("clean")
    noisy = {
        (r["dataset"], r["embedder"], r["level"]): r["noiser"] for r in rows if r["arm"] == "noisy"
    }
    assert all(
        r["noiser"] == noisy[r["dataset"], r["embedder"], r["level"]]
        for r in rows
        if r["arm"] == "clean_noisy"
    )
    assert "Phase 2 verdict: incomplete" not in capsys.readouterr().out

    # noiser.py is edited, then only the cheap phase 0 is re-run
    monkeypatch.setattr(clean_bench, "noise", lambda q, level, lang, rng: f"hey {q} pls")
    bench("--phase", "0")
    out = capsys.readouterr().out
    assert "Phase 2 verdict: incomplete" in out


MISTRAL = "mistralai/mistral-embed-2312"


def test_the_verdict_judges_the_models_of_the_run(bench, capsys):
    bench("--phase", "0", "--datasets", "scifact", "--models", MISTRAL)
    out = capsys.readouterr().out
    assert f"missing fiqa/{MISTRAL}" in out and "te3-small" not in out
    bench(
        "--phase",
        "0",
        "--datasets",
        "scifact",
        "--models",
        TE3,
        "--verdict-models",
        TE3,
        "qwen/qwen3-embedding-4b",
    )
    out = capsys.readouterr().out
    assert "scifact/qwen3-4b" in out and MISTRAL not in out


def _conv(e, arms):
    return [
        {
            "dataset": "topiocqa",
            "embedder": e,
            "lang": "en",
            "arm": a,
            "level": None,
            "cleaner": None if a == "raw" else "A",
            "metrics": {"ndcg@10": v},
        }
        for a, v in arms
    ]


def test_a_partial_conv_run_of_an_unjudged_model_does_not_break_the_report():
    full = (("raw", 0.3), ("clean_nohist", 0.3), ("clean_hist", 0.35))
    rows = _conv("te3-small", full) + _conv("qwen3-4b", full)
    rows += _conv(MISTRAL, full[:2])  # stopped before clean_hist (cap or Ctrl-C)
    md = clean_bench.render_md(rows)
    assert "**Rule 5 verdict:** `keep`" in md and MISTRAL in md  # reported, not judged


def test_the_history_table_pairs_only_rows_of_one_setup():
    full = (("raw", 0.3), ("clean_nohist", 0.3), ("clean_hist", 0.35))
    rows = [dict(r, setup="s1") for e in ("te3-small", "qwen3-4b") for r in _conv(e, full)]
    assert "**Rule 5 verdict:** `keep`" in clean_bench.render_md(rows)
    # a config edit, then a --conv run stopped before clean_hist: never paired with s1's
    rows += [dict(r, setup="s2") for e in ("te3-small", "qwen3-4b") for r in _conv(e, full[:2])]
    assert "**Rule 5 verdict:** incomplete" in clean_bench.render_md(rows)


def test_e3_rows_of_an_older_cleaner_are_left_out_of_the_report():
    rows = [
        dict(r, cleaner=None if r["arm"] == "raw" else "NEW")
        for r in _conv("bm25", (("raw", 0.3), ("clean_nohist", 0.3), ("clean_hist", 0.35)))
    ]
    old = dict(
        rows[1],
        arm="e3_none",
        cleaner="OLD",
        n_queries=2,
        metrics={"ndcg@10": 0.3, "mrr": 0.3, "recall@100": 0.5},
        split={
            s: {"ndcg@10": 0.3, "mrr": 0.3, "recall@100": 0.5, "n": 1} for s in ("same", "switch")
        },
    )
    assert "### History arms" not in clean_bench.render_md([*rows, old])
    assert "| bm25 | none |" in clean_bench.render_md([*rows, dict(old, cleaner="NEW")])


def _overlapping_noise(q, level, lang, rng):  # light and medium share some noisy strings
    if level == "light" or (level == "medium" and len(q) % 2):
        return f"{q} thx"
    return f"hey {q}" if level == "medium" else f"hey {q} thx!!"


def test_changing_levels_never_re_embeds_a_cached_arm(bench, monkeypatch):
    monkeypatch.setattr(clean_bench, "noise", _overlapping_noise)
    for phase in ("0", "2"):
        run = ("--phase", phase, "--datasets", "scifact", "--models", TE3, "--levels")
        bench(*run, "light", "medium", "heavy")
        assert bench(*run, "medium") == 0
        assert bench(*run, "light", "medium", "heavy") == 0
        assert bench(*run, "heavy", "light") == 0


def test_lexical_models_run_free_without_a_key(bench, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert bench("--phase", "2", "--datasets", "scifact", "--models", "bm25", "tfidf") == 0
    rows = bench.rows()
    assert {r["embedder"] for r in rows} == {"bm25", "tfidf"}
    assert {r["arm"] for r in rows} == {"raw", "noisy", "clean_noisy", "clean_raw"}
    raw = [r for r in rows if r["arm"] == "raw"]
    assert all(r["metrics"]["ndcg@10"] > 0.9 and r["metrics"]["recall@100"] == 1.0 for r in raw)
    md = clean_bench.RESULTS_MD.read_text(encoding="utf-8")
    assert "| scifact | bm25 |" in md and "| scifact | tfidf |" in md


def test_results_go_where_asked_and_never_into_the_canonical_report(bench, monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    out = tmp_path / "scratch" / "smoke.jsonl"
    bench("--phase", "0", "--datasets", "scifact", "--models", "bm25", "--results", str(out))
    assert {json.loads(x)["arm"] for x in out.read_text(encoding="utf-8").splitlines()} == {
        "raw",
        "noisy",
    }
    assert "| scifact | bm25 |" in out.with_suffix(".md").read_text(encoding="utf-8")
    assert not clean_bench.RESULTS_JSONL.exists() and not clean_bench.RESULTS_MD.exists()


def test_lexical_models_run_the_history_arm(bench, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    turns = {q: (t, ["what is compound 7"]) for q, t in QUERIES.items()}
    monkeypatch.setattr(clean_bench, "load_topiocqa", lambda *a: (CORPUS, turns, QRELS))
    bench("--phase", "2", "--datasets", "scifact", "--models", "bm25", "--conv")
    conv = [r for r in bench.rows() if r["dataset"] == "topiocqa"]
    assert {(r["embedder"], r["arm"]) for r in conv} == {
        ("bm25", "raw"),
        ("bm25", "clean_nohist"),
        ("bm25", "clean_hist"),
    }


E5 = "intfloat/e5-base-v2"
QWEN = "qwen/qwen3-embedding-4b"


def _sent():
    return [t for batch in Fake.sent for t in batch]


def test_model_card_prefixes_reach_every_embedded_text(bench):
    bench("--phase", "2", "--datasets", "scifact", "--models", E5, "--levels", "medium")
    sent = _sent()
    docs = {clean_bench.doc_text(d) for d in CORPUS.values()}
    assert {t[len("passage: ") :] for t in sent if t.startswith("passage: ")} == docs
    assert all(t.startswith(("passage: ", "query: ")) for t in sent)
    assert {f"query: {q}" for q in QUERIES.values()} <= set(sent)


def test_qwen_gets_its_instruction_on_queries_only(bench):
    bench("--phase", "0", "--datasets", "scifact", "--models", QWEN, "--levels", "medium")
    sent = _sent()
    inst = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
    assert {f"{inst}{q}" for q in QUERIES.values()} <= set(sent)
    assert {clean_bench.doc_text(d) for d in CORPUS.values()} <= set(sent)


def test_english_only_models_skip_thai_datasets(bench):
    assert (
        bench(
            "--phase", "0", "--datasets", "miracl-th", "--models", E5, "bm25", "--levels", "medium"
        )
        == 0
    )
    assert {r["embedder"] for r in bench.rows()} == {"bm25"}
    assert ("miracl-th", E5) not in clean_bench.expected_cells([E5])
    assert ("scifact", E5) in clean_bench.expected_cells([E5])


def test_a_smoke_runs_corpus_vectors_are_reused_by_the_full_run(bench, monkeypatch):
    first = dict(list(CORPUS.items())[:25])
    monkeypatch.setattr(
        clean_bench, "load", lambda ds, dd, ld, lq: (first if ld else CORPUS, QUERIES, QRELS)
    )
    run = ("--phase", "0", "--datasets", "scifact", "--models", TE3, "--levels", "medium")
    bench(*run, "--limit-docs", "25")
    before = len(Fake.sent)
    bench(*run)
    docs = {clean_bench.doc_text(d) for d in CORPUS.values()}
    assert len([t for b in Fake.sent[before:] for t in b if t in docs]) == len(CORPUS) - 25


def test_doc_variants_are_recorded_on_every_row_and_reported(bench, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    turns = {q: (t, []) for q, t in QUERIES.items()}
    monkeypatch.setattr(clean_bench, "load_topiocqa", lambda *a: (CORPUS, turns, QRELS))
    monkeypatch.setattr(clean_bench, "DATASETS", ("scifact",))
    run = (
        "--phase",
        "2",
        "--datasets",
        "scifact",
        "--models",
        "bm25",
        "--levels",
        "medium",
        "--conv",
    )
    bench(*run)
    bench(*run, "--doc-noise", "heavy", "--doc-proc", "normalize_markup")
    rows = bench.rows()
    assert {(r["doc_proc"], r["doc_noise"]) for r in rows} == {
        ("none", "none"),
        ("normalize_markup", "heavy"),
    }
    assert all(r["dataset"] in ("scifact", "topiocqa") for r in rows)
    md = clean_bench.RESULTS_MD.read_text(encoding="utf-8")
    assert "doc_proc=normalize_markup, doc_noise=heavy" in md
    assert md.count("verdict:**") == 3  # phase 0, phase 2, rule 5: once, plain corpus
    bench(*run, "--doc-noise", "heavy", "--doc-proc", "normalize_markup", "--judge-doc-variant")
    md = clean_bench.RESULTS_MD.read_text(encoding="utf-8")
    assert "doc_proc=normalize_markup, doc_noise=heavy (judged)" in md
    assert md.count("verdict:**") == 3


def _cell(arm, v, doc=("none", "none"), level=None):
    return {
        "dataset": "scifact",
        "embedder": "bm25",
        "lang": "en",
        "arm": arm,
        "level": level,
        "metrics": {"ndcg@10": v},
        "doc_proc": doc[0],
        "doc_noise": doc[1],
    }


def test_a_gap_on_min_gap_gets_a_recovery_as_the_verdict_judges_it(monkeypatch):
    monkeypatch.setattr(clean_bench, "DATASETS", ("scifact",))
    rows = [
        _cell("raw", 0.15),
        _cell("noisy", 0.14, level="medium"),  # 0.15 - 0.14 < 0.01 in floats
        dict(_cell("clean_noisy", 0.145, level="medium"), cleaner="A"),
        dict(_cell("clean_raw", 0.15), cleaner="A"),
    ]
    assert _ci_cols(clean_bench.render_md(rows, ["bm25"]), "scifact", "bm25")["recovery"] == "50%"


def test_the_verdict_judges_the_plain_corpus_unless_asked(monkeypatch):
    monkeypatch.setattr(clean_bench, "DATASETS", ("scifact",))
    heavy = ("none", "heavy")
    rows = [
        _cell("raw", 0.5),
        _cell("noisy", 0.3, level="medium"),  # noise hurts: continue
        _cell("raw", 0.5, heavy),
        _cell("noisy", 0.5, heavy, "medium"),
    ]  # later: pivot
    md = clean_bench.render_md(rows, ["bm25"])
    assert "**Phase 0 verdict:** `continue`" in md and "`pivot`" not in md
    md = clean_bench.render_md(rows, ["bm25"], doc=heavy)
    assert "**Phase 0 verdict:** `pivot`" in md and "`continue`" not in md
    old = [{k: v for k, v in r.items() if not k.startswith("doc_")} for r in rows[:2]]
    assert "`continue`" in clean_bench.render_md(old, ["bm25"])


def test_a_doc_variant_embeds_only_the_documents_it_changes(bench, monkeypatch):
    from nrag import clean_document

    messy = {
        d: (
            {"title": c["title"], "text": c["text"].replace(" ", "  ")}
            if int(d[1:]) % 10 == 3
            else c
        )
        for d, c in CORPUS.items()
    }
    monkeypatch.setattr(clean_bench, "load", lambda *a: (messy, QUERIES, QRELS))
    run = ("--phase", "0", "--datasets", "scifact", "--models", TE3, "--levels", "medium")
    bench(*run)
    before = len(Fake.sent)
    bench(*run, "--doc-proc", "clean_document")
    texts = [clean_bench.doc_text(d) for d in messy.values()]
    changed = {clean_document(t) for t in texts if clean_document(t) != t}
    assert len(changed) == 4
    assert [t for b in Fake.sent[before:] for t in b] == sorted(changed)


def _estimate(out):
    """{(model, dataset): (texts, to_embed, tokens, usd)} and the total USD from a printout."""
    rows, total = {}, None
    for line in out.splitlines():
        f = line.split()
        if len(f) == 6 and f[2].isdigit():
            rows[f[0], f[1]] = (
                int(f[2]),
                int(f[3]),
                float(f[4].replace(",", "")),
                float(f[5].lstrip("$")),
            )
        elif f[:1] == ["total"]:
            total = float(f[-1].lstrip("$"))
    return rows, total


def test_dry_run_prices_the_plan_with_no_key_and_no_calls(bench, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    run = ("--phase", "0", "--datasets", "scifact", "--models", TE3, "bm25", "--levels", "medium")
    bench(*run, "--dry-run")
    rows, total = _estimate(capsys.readouterr().out)
    texts, new, tokens, usd = rows[TE3, "scifact"]
    assert texts == new > len(CORPUS) and tokens > 0 and usd > 0
    assert rows["bm25", "scifact"][1:] == (0, 0.0, 0.0) and total == pytest.approx(usd, abs=1e-4)
    assert Fake.sent == [] and not clean_bench.RESULTS_JSONL.exists()

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    bench(*run)  # embeds; the estimate is printed first
    assert _estimate(capsys.readouterr().out)[0][TE3, "scifact"] == rows[TE3, "scifact"]
    bench(*run, "--dry-run")  # the corpus is cached now
    after = _estimate(capsys.readouterr().out)[0][TE3, "scifact"]
    assert after[1] == new - len(CORPUS) and after[3] < usd


def test_a_run_over_the_cap_estimate_sends_nothing(bench, monkeypatch, tmp_path, capsys):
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
            "--cost-cap",
            "0.000001",
            "--cache",
            str(tmp_path / "cache"),
        ],
    )
    assert clean_bench.main() == 2
    assert Fake.sent == [] and "exceeds --cost-cap $0.000001" in capsys.readouterr().err


def test_the_script_measures_this_checkout_s_nrag(tmp_path):
    """``python benchmarks/clean_bench.py`` puts benchmarks/ first on sys.path; an installed or
    editable ``nrag`` elsewhere must not be the one it scores."""
    import os
    import subprocess

    bench_dir = Path(clean_bench.__file__).resolve().parent
    code = (
        f"import sys; sys.path[0] = {str(bench_dir)!r}; import clean_bench, nrag; "
        "print(nrag.__file__)"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert Path(out.strip()).resolve().is_relative_to(bench_dir.parent / "nrag")


def _edit_retriever(mp):
    import lexical

    mp.setattr(lexical, "K1", 0.05)
    mp.setattr(lexical, "B", 1.0)


@pytest.mark.parametrize(
    "model, extra, edit",
    [
        ("bm25", (), None),  # no edit: still pairs
        ("bm25", (), _edit_retriever),
        (TE3, (), lambda mp: mp.setitem(clean_bench.PREFIXES, TE3, ("query: ", ""))),
        (
            "bm25",
            (),
            lambda mp: mp.setattr(
                clean_bench, "load", lambda *a: (dict(list(CORPUS.items())[:30]), QUERIES, QRELS)
            ),
        ),  # loader sampling
        (
            "bm25",
            ("--doc-noise", "heavy", "--judge-doc-variant"),  # doc_noiser edit
            lambda mp: mp.setattr(
                clean_bench, "noise_doc", lambda ti, te, lvl, rng: f"{ti} {te} x"
            ),
        ),
    ],
)
def test_rows_of_an_older_setup_are_never_paired(bench, monkeypatch, capsys, model, extra, edit):
    monkeypatch.setattr(clean_bench, "DATASETS", ("scifact",))
    run = ("--datasets", "scifact", "--models", model, "--levels", "medium", *extra)
    bench("--phase", "2", *run)
    judged = re.compile(r"Phase 2 verdict: (ship|fail)")
    assert judged.search(capsys.readouterr().out)
    if edit:
        edit(monkeypatch)  # a config edit, then only the cheap phase 0 is re-run
    bench("--phase", "0", *run)
    assert bool(judged.search(capsys.readouterr().out)) == (edit is None)


def _ci_cols(md, dataset, embedder):
    """{column header: cell text} for the first table row of (dataset, embedder)."""
    lines = md.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"| {dataset} | {embedder} |"):
            head = next(lines[j] for j in range(i, -1, -1) if lines[j].startswith("| dataset"))
            return dict(
                zip(
                    [h.strip() for h in head.split("|")],
                    [c.strip() for c in line.split("|")],
                    strict=False,
                )
            )
    raise AssertionError(f"no row for {dataset}/{embedder}")


def _noise_hurts(q, level, lang, rng):  # half the queries get a term pointing at d0
    return f"{q} compound 0 compound 0" if len(q) % 2 else f"hi {q}"


def test_per_query_scores_back_paired_cis_in_the_report(bench, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(clean_bench, "DATASETS", ("scifact",))
    monkeypatch.setattr(clean_bench, "noise", _noise_hurts)
    bench("--phase", "2", "--datasets", "scifact", "--models", "bm25", "--levels", "medium")
    rows = bench.rows()
    side = clean_bench.read_perq(clean_bench.RESULTS_JSONL.with_suffix(".perq.jsonl"))
    for r in rows:
        per = side[r["pq"]]
        assert len(per) == r["n_queries"]
        assert sum(per.values()) / len(per) == pytest.approx(r["metrics"]["ndcg@10"])
    cols = _ci_cols(clean_bench.RESULTS_MD.read_text(encoding="utf-8"), "scifact", "bm25")
    raw, noisy, cn = (float(cols[k]) for k in ("raw", "noisy", "clean(noisy)"))
    cis = {}
    for col, delta in (
        ("noisy−raw (95% CI)", noisy - raw),
        ("clean(noisy)−noisy (95% CI)", cn - noisy),
    ):
        point, lo, hi = map(float, re.match(r"(\S+) \[(\S+), (\S+)\]", cols[col]).groups())
        assert point == pytest.approx(delta, abs=1e-4) and lo <= point <= hi
        cis[col] = lo, hi
    lo, hi = cis["noisy−raw (95% CI)"]
    assert noisy < raw and lo < hi
    # rows written before the sidecar existed still render, without CIs
    old = [{k: v for k, v in r.items() if k != "pq"} for r in rows]
    assert (
        _ci_cols(clean_bench.render_md(old, ["bm25"]), "scifact", "bm25")["noisy−raw (95% CI)"]
        == "—"
    )


TYPES = ("greeting", "trailing", "emoji", "elongation")


def test_each_noise_type_gets_its_own_noisy_and_clean_arms(bench, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(clean_bench, "DATASETS", ("scifact",))
    bench(
        "--phase",
        "2",
        "--datasets",
        "scifact",
        "--models",
        "bm25",
        "--levels",
        "medium",
        "--noise-types",
        *TYPES,
    )
    rows = bench.rows()
    assert {(r["arm"], r["level"]) for r in rows} == {
        ("raw", None),
        ("clean_raw", None),
        *((a, lv) for a in ("noisy", "clean_noisy") for lv in ("medium", *TYPES)),
    }
    greet = next(r for r in rows if r["arm"] == "noisy" and r["level"] == "greeting")
    assert greet["changed"] == 1.0 and greet["noiser"]
    md = clean_bench.RESULTS_MD.read_text(encoding="utf-8")
    for t in TYPES:
        assert f"### Noise type: {t}" in md
    assert "changed by the noiser: scifact 100%" in md
    assert md.count("verdict:**") == 2  # still judged at medium only


def test_changed_is_the_share_an_arm_changed_of_its_own_input(bench, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(clean_bench, "DATASETS", ("scifact",))
    monkeypatch.setattr(
        clean_bench,
        "noise",  # clean() undoes every other one: back to raw
        lambda q, level, lang, rng: f"hey {q}" if len(q) % 2 else q,
    )
    bench("--phase", "2", "--datasets", "scifact", "--models", "bm25", "--levels", "medium")
    changed = {r["arm"]: r["changed"] for r in bench.rows()}
    share = sum(len(q) % 2 for q in QUERIES.values()) / N
    assert 0 < share < 1
    assert changed == {"raw": 0, "noisy": share, "clean_noisy": share, "clean_raw": 0}


def test_noise_types_never_re_embed_a_cached_arm(bench):
    run = ("--phase", "2", "--datasets", "scifact", "--models", TE3, "--levels", "medium")
    bench(*run, "--noise-types", *TYPES)
    assert bench(*run) == 0
    assert bench(*run, "--noise-types", *TYPES) == 0
    assert bench(*run, "--noise-types", "emoji") == 0


def _fake_clean(text, history=None):
    return text.lower() if not history else f"{history[-1].lower()} {text.lower()}"


def test_history_arms_build_each_e3_query():
    h = ["Tell me about Dunkirk", "who directed Dunkirk"]
    arms = clean_bench.history_arms("When was it released", h, True, _fake_clean)
    cur, prev = "when was it released", "who directed dunkirk when was it released"
    assert arms == {
        "none": cur,
        "trigger": prev,
        "prev": prev,
        "all": f"tell me about dunkirk {prev}",
        "first_prev": f"tell me about dunkirk {prev}",
        "oracle": prev,
        "pronoun": prev,
    }
    arms = clean_bench.history_arms("Who scored the music", h, False, _fake_clean)
    assert arms["oracle"] == arms["pronoun"] == arms["none"] == "who scored the music"
    one = clean_bench.history_arms("and the cast", ["Dunkirk"], True, _fake_clean)
    assert one["first_prev"] == one["prev"] == "dunkirk and the cast"  # first is prev: once
    assert set(clean_bench.history_arms("Dunkirk", [], True, _fake_clean).values()) == {"dunkirk"}
    blank = clean_bench.history_arms("why", ["   "], True, lambda t, history=None: t.strip())
    assert blank["prev"] == blank["all"] == "why"  # no stray spaces


@pytest.mark.parametrize(
    "text, hit",
    [
        ("It was released in 2017", True),
        ("what about their cast", True),
        ("who is she?", True),
        ("when was he born", True),
        ("what did his father do", True),
        ("who lives there", True),
        ("what is there to see there", True),
        # existential "there" points at nothing
        ("is there a sequel", False),
        ("Are there any lakes nearby", False),
        ("there were other films?", False),
        ("has there been a remake", False),
        ("go with the item list", False),
        ("Dunkirk release date", False),
        ("where is here", False),
        ("มันออกฉายเมื่อไหร่", True),
        ("ที่นี่เปิดกี่โมง", True),
        ("หนังเรื่องดันเคิร์ก", False),
    ],
)
def test_the_pronoun_trigger_matches_whole_words(text, hit):
    assert bool(clean_bench.PRONOUN.search(text)) == hit


# conv 1: same topic, then a switch; conv 2: same topic; first turns are left out of E3
TURNS = {
    "1_1": ("what is compound 3", []),
    "1_2": ("is compound 3 toxic to cells", ["what is compound 3"]),
    "1_3": ("compound 5", ["what is compound 3", "is compound 3 toxic to cells"]),
    "2_1": ("compound 7 effect", []),
    "2_2": ("and on cells", ["compound 7 effect"]),
}
TOPICS = {"1_1": "c3", "1_2": "c3", "1_3": "c5", "2_1": "c7", "2_2": "c7"}
TURN_QRELS = {
    "1_1": {"d3": 1},
    "1_2": {"d3": 1},
    "1_3": {"d5": 1},
    "2_1": {"d7": 1},
    "2_2": {"d7": 1},
}


@pytest.fixture
def conv(bench, monkeypatch):
    monkeypatch.setattr(clean_bench, "load_topiocqa", lambda *a: (CORPUS, TURNS, TURN_QRELS))
    monkeypatch.setattr(clean_bench, "load_topiocqa_topics", lambda *a: TOPICS)
    monkeypatch.setattr(clean_bench, "DATASETS", ("scifact",))
    return bench


def test_conv_arms_score_later_turns_split_by_topic(conv, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    run = ("--phase", "2", "--datasets", "scifact", "--models", "bm25", "--levels", "medium")
    conv(*run, "--conv")
    before = {r["arm"]: r for r in conv.rows() if r["dataset"] == "topiocqa"}
    n0 = len(conv.rows())
    conv(*run, "--conv-arms")  # implies --conv
    rows = [r for r in conv.rows()[n0:] if r["dataset"] == "topiocqa"]
    e3 = {r["arm"]: r for r in rows if r["arm"].startswith("e3_")}
    assert set(e3) == {f"e3_{a}" for a in clean_bench.E3_ARMS}
    for r in rows:  # the rule 5 rows are untouched
        if r["arm"] in before:
            assert (r["metrics"], r["setup"]) == (
                before[r["arm"]]["metrics"],
                before[r["arm"]]["setup"],
            )
    for r in e3.values():
        assert r["n_queries"] == 3 and r["cleaner"] == before["clean_hist"]["cleaner"]
        assert (r["split"]["same"]["n"], r["split"]["switch"]["n"]) == (2, 1)
        assert r["setup"] == before["raw"]["setup"]
    assert e3["e3_none"]["split"]["switch"]["ndcg@10"] == 1.0  # "compound 5" alone
    assert e3["e3_prev"]["split"]["switch"]["ndcg@10"] < 1.0  # carrying compound 3 misleads
    assert e3["e3_oracle"]["split"]["switch"] == e3["e3_none"]["split"]["switch"]
    md = clean_bench.RESULTS_MD.read_text(encoding="utf-8")
    assert "### History arms (E3" in md and "| bm25 | oracle |" in md
    assert "n = 3 (same topic 2, switch 1)" in md
    row = next(ln for ln in md.splitlines() if ln.startswith("| bm25 | prev |")).split("|")
    point = float(row[-2].split()[0])  # nDCG@10 − none, paired CI
    assert point == pytest.approx(
        e3["e3_prev"]["metrics"]["ndcg@10"] - e3["e3_none"]["metrics"]["ndcg@10"], abs=1e-4
    )


def test_conv_arms_never_re_embed_a_cached_arm(conv):
    run = ("--phase", "2", "--datasets", "scifact", "--models", TE3, "--levels", "medium")
    conv(*run, "--conv")
    conv(*run, "--conv-arms")
    assert conv(*run, "--conv") == 0
    assert conv(*run, "--conv-arms") == 0
