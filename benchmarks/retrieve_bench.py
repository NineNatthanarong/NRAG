"""nrag.retrieve (Index, Session): the numbers in the README's "Search without an embedder"
section and the CHANGELOG's 0.4.0 "Measured" list.

No model and no network: nrag.retrieve is BM25 in pure Python. The datasets must already be in
--data-dir (the other benchmarks fetch them; a missing BEIR set stops the run, and
HF_HUB_OFFLINE=1 keeps the Hugging Face loaders offline):

- scifact, nfcorpus, fiqa: BEIR test splits (bench_common.load_beir_stdlib).
- MIRACL-th dev, 733 queries: on the benchmark's 57k-passage sample (load_miracl_th, seed 0)
  or, with --full, on the whole corpus (542,166 passages, docs-0 and docs-1 in file order).
- TopiOCQA dev, 2,514 turns in 205 conversations, 20k passages (load_topiocqa, seed 0).

Documents are added in sorted-id order, title and text, and queries run in sorted-id order
(section 7: topic-file order). Metrics are nDCG@10 and recall@100 (ir_metrics). CIs are 95%
paired-bootstrap intervals over queries, 1000 resamples, seed 0 (bench_common.paired_ci);
TopiOCQA also resamples conversations, turn-weighted. Random noise is seeded per query.

Run from the repository root (pythainlp installed, as ``pip install -e ".[bench,thai]"``):

    python benchmarks/retrieve_bench.py --data-dir datasets               # 1, 3, 6, 7 (~25 min)
    python benchmarks/retrieve_bench.py --sections quality --dense RUNS/p2-dense.jsonl   # 1 + 2
    python benchmarks/retrieve_bench.py --sections --no-pythainlp         # 5
    python benchmarks/retrieve_bench.py --sections --full                 # 4 (~3 GB, ~25 min)
    python benchmarks/retrieve_bench.py --sections --cost                 # 8

1 quality       Index() and Index(fusion=False) on the four test sets, raw queries and the
                heavy chat-noise arm (clean_bench.noisy_texts); CIs fusion=False - Index and
                Index - "BM25 on plain words" (benchmarks/lexical.py bm25, k1=0.9 b=0.4).
2 --dense PATH  Index - each embedder on raw queries, from a clean_bench phase-2 rows file
                and its .perq.jsonl sidecar (OpenRouter models, see clean_bench.py).
3 thai          MIRACL-th sample: the 0.4.0 Thai rules on vs off, and lead_prior=0.1 with lead
                flags on each article's first passage (id ends "#0"). "Off" is checked to be
                commit 492a897's ranking, top-100 ids and scores, on every query: this needs
                the git history (in a shallow clone, ``git fetch --unshallow``) and is
                checked before any section runs.
4 --full        section 3 on the full MIRACL-th corpus.
5 --no-pythainlp  MIRACL-th sample with Thai by character bigrams only (no segmenter).
6 session       TopiOCQA dev: Session vs Index.search(message, history=earlier messages).
7 alone         MIRACL-th sample: a new question with the previous query of the split as
                unrelated history, Session and Index+history vs no history.
8 --cost        build seconds, index MB (tracemalloc, a separate run), search p50/p99 at k=10
                on scifact, fiqa, MIRACL-th sample; one process per cell. Timings depend on load;
                MB moves by about 1 MB with the interpreter's interned-string table (scifact),
                and fiqa's includes pythainlp's dictionary (one fiqa document has Thai).

Each section prints a report, writes OUT/<section>.json (its means, CIs and per-query rows;
--out, default .bench_cache/retrieve) and merges its means and CIs into OUT/summary.json.
Expected numbers: benchmarks/results/retrieve_bench.json, the summary.json of every section
run on 0.4.0 (pythainlp 5.4.1, Apple M4); README.md and CHANGELOG.md quote them rounded.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from functools import cache, partial
from itertools import islice
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # this checkout's nrag, never another one an install would give

import numpy as np  # noqa: E402
from bench_common import (  # noqa: E402
    _hf_file,
    load_beir_stdlib,
    load_miracl_th,
    load_topiocqa,
    paired_ci,
)
from clean_bench import (  # noqa: E402
    doc_text,
    lang_of,
    noisy_texts,
    perq_path,
    read_perq,
    read_rows,
)
from ir_metrics import ndcg_at_k, recall_at_k  # noqa: E402
from lexical import LexicalIndex  # noqa: E402

import nrag  # noqa: E402
import nrag.retrieve as R  # noqa: E402

MIRACL = "miracl-th"
DATASETS = ("scifact", "nfcorpus", "fiqa", MIRACL)
CONFIGS: dict[str, dict[str, Any]] = {"Index()": {}, "fusion=False": {"fusion": False}}
SECTIONS = ("quality", "thai", "session", "alone")
BASE_COMMIT = "492a897"  # nrag.retrieve before the 0.4.0 Thai rules
# The Thai rules off, in nrag.retrieve's own settings: k1 0.9 and title b 0 as before, no title
# or answer-type bonus, question words kept. thai_runs checks it is BASE_COMMIT's ranking.
RULES_OFF: dict[str, Any] = {
    "TH_K1": 0.9,
    "TITLE_B": 0.0,
    "TQ_W": 0.0,
    "ATYPE_W": 0.0,
    "_strip_qwords": lambda text: text,
}
LEAD = 0.1

Qrels = dict[str, dict[str, int]]
Search = Callable[[str], list[tuple[Hashable, float]]]


@cache
def load(ds: str, data_dir: str) -> tuple[dict[str, dict], list[str], dict[str, str], Qrels]:
    """corpus, doc ids in the order they are added (sorted), queries, qrels."""
    if ds == MIRACL:
        corpus, queries, qrels = load_miracl_th(data_dir)
    elif not (Path(data_dir) / ds / "corpus.jsonl").exists():  # load_beir_stdlib would download
        sys.exit(f"{ds} is not in {data_dir}: fetch it first (see the module docstring)")
    else:
        corpus, queries, qrels = load_beir_stdlib(ds, data_dir, split="test")
    return corpus, sorted(corpus), queries, qrels


def build(ds: str, data_dir: str, lead: bool = False, **kw: Any) -> R.Index:
    corpus, ids, _, _ = load(ds, data_dir)
    ix = R.Index(**kw)
    ix.add(
        [corpus[d]["text"] for d in ids],
        ids,
        titles=[corpus[d]["title"] for d in ids],
        lead=[d.endswith("#0") for d in ids] if lead else None,
    )
    return ix


@cache
def thai_index(data_dir: str) -> R.Index:
    """Index() over the MIRACL-th sample, lead flags given: they change nothing at lead_prior=0."""
    return build(MIRACL, data_dir, lead=True)


@contextmanager
def patched(**attrs: Any) -> Iterator[None]:
    """nrag.retrieve's module attributes set for the block, then put back."""
    old = {k: getattr(R, k) for k in attrs}
    for k, v in attrs.items():
        setattr(R, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(R, k, v)


@cache
def base_module() -> Any:
    """BASE_COMMIT's nrag/retrieve.py from git, loaded as nrag._base_retrieve: it imports
    this checkout's cleaner, so that must be BASE_COMMIT's too."""
    git = ["git", "-C", str(ROOT)]
    shared = [f"nrag/{f}" for f in ("cleaner.py", "rules.py", "lexicon.py", "_snowball.py")]
    rc = subprocess.run([*git, "diff", "--quiet", BASE_COMMIT, "--", *shared]).returncode
    if rc == 1:
        sys.exit(
            f"section 3 (thai): the cleaner differs from {BASE_COMMIT}'s, so its rules-off "
            "check cannot run; leave thai out of --sections"
        )
    if rc:
        sys.exit(
            f"section 3 (thai) loads {BASE_COMMIT} from git: run `git fetch --unshallow` "
            "in a shallow clone, or leave thai out of --sections"
        )
    src = subprocess.run(
        [*git, "show", f"{BASE_COMMIT}:nrag/retrieve.py"], check=True, capture_output=True
    ).stdout
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "retrieve.py"
        path.write_bytes(src)
        spec = importlib.util.spec_from_file_location("nrag._base_retrieve", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def mean(x: dict[str, float]) -> float:
    return sum(x.values()) / len(x)


def score(ranks: dict[str, list], qrels: Qrels, keep: int = 10) -> dict[str, Any]:
    """Per-query nDCG@10, recall@100 and the first ``keep`` ids of each ranking."""
    pq = {q: ndcg_at_k(r, qrels[q], 10) for q, r in ranks.items()}
    pr = {q: recall_at_k(r, qrels[q], 100) for q, r in ranks.items()}
    return {
        "n": len(pq),
        "ndcg@10": mean(pq),
        "recall@100": mean(pr),
        "pq": pq,
        "pr100": pr,
        f"top{keep}": {q: r[:keep] for q, r in ranks.items()},
    }


def run(search: Search, texts: dict[str, str], qrels: Qrels, keep: int = 10) -> dict[str, Any]:
    return score({q: [d for d, _ in search(texts[q])] for q in sorted(texts)}, qrels, keep)


def bm25_search(ds: str, data_dir: str) -> Search:
    corpus, ids, _, _ = load(ds, data_dir)
    bm = LexicalIndex("bm25", [doc_text(corpus[d]) for d in ids])
    return lambda text: [(ids[i], s) for i, s in bm.search(text, 100)]


def show(where: str, name: str, r: dict[str, Any]) -> dict[str, Any]:
    rec = f" R@100={r['recall@100']:.4f}" if "recall@100" in r else ""
    print(f"  {where:9s} {name:34s} nDCG@10={r['ndcg@10']:.4f}{rec} n={r['n']}")
    return {"where": where, "name": name} | {
        k: r[k] for k in ("n", "ndcg@10", "recall@100") if k in r
    }


def compare(
    cis: list[dict[str, Any]],
    where: str,
    metric: str,
    name: str,
    a: dict[str, float],
    b: dict[str, float],
    boot: Callable[..., tuple[float, float, float]] = paired_ci,
) -> None:
    """Mean of a - b with its 95% CI, printed and added to ``cis``; * when it excludes 0."""
    assert a.keys() == b.keys(), f"{where} {name}: the two sides cover different queries"
    d, lo, hi = boot(a, b)
    cis.append(
        {"where": where, "metric": metric, "name": name, "n": len(a), "a": mean(a), "b": mean(b)}
        | {"diff": d, "lo": lo, "hi": hi}
    )
    sig = " *" if lo > 0 or hi < 0 else ""
    print(
        f"  {where:9s} {metric:10s} {name:44s} {mean(a):.4f} vs {mean(b):.4f}  "
        f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}"
    )


def conv_ci(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, float]:
    """Turn-weighted mean of a - b and its 95% CI from resampling whole conversations
    (turn ids "{conversation}_{turn}"), 1000 resamples, seed 0."""
    qs = sorted(a.keys() & b.keys())
    convs = sorted({q.rsplit("_", 1)[0] for q in qs})
    at = {c: i for i, c in enumerate(convs)}
    s, n = np.zeros(len(convs)), np.zeros(len(convs))
    for q in qs:
        s[at[q.rsplit("_", 1)[0]]] += a[q] - b[q]
        n[at[q.rsplit("_", 1)[0]]] += 1
    idx = np.random.default_rng(0).integers(0, len(convs), (1000, len(convs)))
    lo, hi = np.percentile(s[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
    return float(s.sum() / n.sum()), float(lo), float(hi)


# ------------------------------------------------------------------ sections
def quality(args: argparse.Namespace) -> tuple[dict, dict]:
    """1 (and 2 with --dense): test-split quality of both configs, raw and heavy noise."""
    dense = dense_rows(args.dense) if args.dense else {}
    means: list[dict] = []
    cis: list[dict] = []
    rows: dict[str, dict] = {}
    for ds in DATASETS:
        _, _, queries, qrels = load(ds, args.data_dir)
        qids = sorted(queries)
        heavy = noisy_texts(ds, lang_of(ds), queries, qids, "heavy")
        arms = {"raw": queries, "heavy": dict(zip(qids, heavy, strict=True))}
        res = {}
        for cfg, kw in CONFIGS.items():
            ix = build(ds, args.data_dir, **kw)
            for arm, texts in arms.items():
                res[f"{cfg} {arm}"] = run(partial(ix.search, k=100), texts, qrels)
            del ix
        res["BM25 raw"] = run(bm25_search(ds, args.data_dir), queries, qrels)
        for name, r in res.items():
            means.append(show(ds, name, r))
        for metric, key in (("ndcg@10", "pq"), ("recall@100", "pr100")):
            for arm in arms:
                a, b = res[f"fusion=False {arm}"], res[f"Index() {arm}"]
                compare(cis, ds, metric, f"fusion=False - Index() [{arm}]", a[key], b[key])
            for cfg in CONFIGS:
                a, b = res[f"{cfg} raw"], res["BM25 raw"]
                compare(cis, ds, metric, f"{cfg} - BM25 on plain words", a[key], b[key])
        for model, pq in sorted((m, pq) for (d, m), pq in dense.items() if d == ds):
            for cfg in CONFIGS:
                compare(cis, ds, "ndcg@10", f"{cfg} - {model}", res[f"{cfg} raw"]["pq"], pq)
        rows[ds] = res
    if not args.dense:
        print("  embedder comparison skipped: no --dense rows file given")
    return {"means": means, "ci": cis, "dense": args.dense.name if args.dense else ""}, rows


def dense_rows(path: Path) -> dict[tuple[str, str], dict[str, float]]:
    """(dataset, model) -> {qid: nDCG@10} of each embedder's raw arm on the plain corpus."""
    perq = read_perq(perq_path(path))
    out: dict[tuple[str, str], dict[str, float]] = {}
    for r in read_rows(path):
        if r["arm"] != "raw" or r.get("limited") or r["dataset"] not in DATASETS:
            continue
        if r.get("doc_noise", "none") != "none" or r.get("doc_proc", "none") != "none":
            continue
        key = (r["dataset"], r["model"].split("/")[-1])
        assert key not in out, f"{path}: two raw rows for {key}"
        out[key] = perq[r["pq"]]
    return out


def thai_runs(
    ix: R.Index, queries: dict[str, str], qrels: Qrels, check: Search | None, keep: int
) -> dict[str, dict]:
    """The Thai rules off, on, and on with lead_prior=LEAD. ``check`` (BASE_COMMIT's search at
    k=100 over the same documents) must give the rules-off ids and scores on every query."""
    with patched(**RULES_OFF):
        off = {q: ix.search(queries[q], k=100) for q in sorted(queries)}
    if check:
        same = sum(off[q] == check(queries[q]) for q in off)
        print(f"  rules off vs {BASE_COMMIT}: same top-100 ids and scores on {same}/{len(off)}")
        assert same == len(off), f"the rules-off settings no longer give {BASE_COMMIT}'s ranking"
    return {
        "rules off": score({q: [d for d, _ in h] for q, h in off.items()}, qrels, keep),
        "rules on": run(partial(ix.search, k=100), queries, qrels, keep),
        f"rules on + lead {LEAD}": run(
            partial(ix.search, k=100, lead_prior=LEAD), queries, qrels, keep
        ),
    }


def thai_report(where: str, res: dict[str, dict]) -> dict[str, Any]:
    cis: list[dict] = []
    means = [show(where, name, r) for name, r in res.items()]
    off, on, lead = res.values()
    compare(cis, where, "ndcg@10", "rules on - rules off", on["pq"], off["pq"])
    compare(cis, where, "recall@100", "rules on - rules off", on["pr100"], off["pr100"])
    compare(cis, where, "ndcg@10", f"rules on + lead {LEAD} - rules on", lead["pq"], on["pq"])
    compare(cis, where, "ndcg@10", f"rules on + lead {LEAD} - rules off", lead["pq"], off["pq"])
    return {"means": means, "ci": cis}


def thai(args: argparse.Namespace) -> tuple[dict, dict]:
    """3: the Thai rules on the MIRACL-th sample, rules off proven equal to BASE_COMMIT."""
    corpus, ids, queries, qrels = load(MIRACL, args.data_dir)
    base = base_module().Index()
    base.add([corpus[d]["text"] for d in ids], ids, titles=[corpus[d]["title"] for d in ids])
    res = thai_runs(thai_index(args.data_dir), queries, qrels, partial(base.search, k=100), 10)
    return thai_report(MIRACL, res), res


def full(args: argparse.Namespace) -> tuple[dict, dict]:
    """4: section 3 on the full MIRACL-th corpus, streamed into one Index in batches."""
    _, queries, qrels = load_miracl_th(args.data_dir, n_distractors=0)  # topics and qrels only
    ix = R.Index()
    t0 = time.perf_counter()
    for part in ("docs-0.jsonl.gz", "docs-1.jsonl.gz"):
        path = _hf_file("miracl/miracl-corpus", f"miracl-corpus-v1.0-th/{part}", args.data_dir)
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            lines = map(json.loads, fh)
            while batch := list(islice(lines, 20_000)):
                ids = [str(d["docid"]) for d in batch]
                ix.add(
                    [d.get("text", "") for d in batch],
                    ids,
                    titles=[d.get("title", "") for d in batch],
                    lead=[i.endswith("#0") for i in ids],
                )
        print(f"  {part}: {len(ix)} passages, {time.perf_counter() - t0:.0f} s")
    build_s = time.perf_counter() - t0
    res = thai_runs(ix, queries, qrels, None, 100)  # top-100 kept: the whole ranking scored
    where = "miracl-th full"
    return {"n_docs": len(ix), "build_s": build_s} | thai_report(where, res), res


def nothai(args: argparse.Namespace) -> tuple[dict, dict]:
    """5: the MIRACL-th sample without pythainlp (Thai by character bigrams) vs with it."""
    _, _, queries, qrels = load(MIRACL, args.data_dir)
    assert R._thai_segmenter() is not None, "pythainlp is not installed: nothing to compare"
    with patched(_thai_segmenter=lambda: None):  # what nrag.retrieve sees when the import fails
        assert R._thai("ทดสอบ") == ["ทด", "ดส", "สอ", "อบ"]
        res = {
            "bigrams only": run(partial(build(MIRACL, args.data_dir).search, k=100), queries, qrels)
        }
    res["pythainlp"] = run(partial(thai_index(args.data_dir).search, k=100), queries, qrels)
    cis: list[dict] = []
    means = [show(MIRACL, name, r) for name, r in res.items()]
    a, b = res["bigrams only"], res["pythainlp"]
    compare(cis, MIRACL, "ndcg@10", "bigrams only - pythainlp", a["pq"], b["pq"])
    compare(cis, MIRACL, "recall@100", "bigrams only - pythainlp", a["pr100"], b["pr100"])
    return {"means": means, "ci": cis}, res


def session(args: argparse.Namespace) -> tuple[dict, dict]:
    """6: TopiOCQA dev, one Session per conversation vs Index.search with the history."""
    corpus, turns, qrels = load_topiocqa(args.data_dir)
    ids = sorted(corpus)
    # A title is "Page [SEP] Section": the page is the title a Session carries, and the
    # section starts the text, so the indexed text is clean_bench's doc_text.
    pages = [corpus[d]["title"].split(" [SEP] ")[0] for d in ids]
    docs = [
        corpus[d]["title"][len(p) :].lstrip() + " " + corpus[d]["text"]
        for d, p in zip(ids, pages, strict=True)
    ]
    order = sorted(turns, key=lambda q: tuple(map(int, q.rsplit("_", 1))))
    means: list[dict] = []
    cis: list[dict] = []
    rows = {}
    for cfg, kw in CONFIGS.items():
        ix = R.Index(**kw)
        ix.add(docs, ids, titles=pages)
        chat, conv = R.Session(ix), ""
        ses, hist = {}, {}
        for q in order:
            if q.rsplit("_", 1)[0] != conv:
                chat.reset()
                conv = q.rsplit("_", 1)[0]
            message, history = turns[q]
            ses[q] = ndcg_at_k([d for d, _ in chat.search(message, k=10)], qrels[q], 10)
            hits = ix.search(message, k=10, history=history)
            hist[q] = ndcg_at_k([d for d, _ in hits], qrels[q], 10)
        for name, pq in ((f"{cfg} Session", ses), (f"{cfg} search(history=)", hist)):
            means.append(show("topiocqa", name, {"n": len(pq), "ndcg@10": mean(pq)}))
        compare(cis, "topiocqa", "ndcg@10", f"{cfg} Session - history, by turn", ses, hist)
        compare(cis, "topiocqa", "ndcg@10", f"{cfg} Session - history, by conv", ses, hist, conv_ci)
        rows[cfg] = {"session": ses, "hist": hist}
    return {"means": means, "ci": cis}, rows


def alone(args: argparse.Namespace) -> tuple[dict, dict]:
    """7: MIRACL-th sample, each query sent with the previous one (topic-file order) as history."""
    _, _, queries, qrels = load(MIRACL, args.data_dir)
    ix = thai_index(args.data_dir)
    qids = list(queries)  # the topics file's order: "the previous query" is the one before
    chat = R.Session(ix)
    plain, hist, ses = {}, {}, {}
    for i, q in enumerate(qids):
        before = [queries[qids[i - 1]]] if i else []
        plain[q] = ndcg_at_k([d for d, _ in ix.search(queries[q], k=10)], qrels[q], 10)
        hits = ix.search(queries[q], k=10, history=before)
        hist[q] = ndcg_at_k([d for d, _ in hits], qrels[q], 10)
        chat.reset()
        for h in before:
            chat.search(h, k=10)
        ses[q] = ndcg_at_k([d for d, _ in chat.search(queries[q], k=10)], qrels[q], 10)
    cis: list[dict] = []
    for name, a, b in (
        ("Session - plain", ses, plain),
        ("Index+history - plain", hist, plain),
        ("Session - Index+history", ses, hist),
    ):
        compare(cis, MIRACL, "ndcg@10", name, a, b)
    return {"ci": cis}, {"plain": plain, "hist": hist, "sess": ses}


def cost_cell(data_dir: str, ds: str, cfg: str, mode: str) -> dict[str, Any]:
    """One cost cell, in a process of its own: build seconds and search ms (mode "time"), or
    the bytes the index holds by tracemalloc (mode "mem", slower, so a separate run)."""
    _, _, queries, _ = load(ds, data_dir)
    texts = [queries[q] for q in sorted(queries)]
    seg = "pythainlp" if R._thai_segmenter() else "none"  # imports pythainlp before measuring
    if ds == MIRACL:
        R._thai("ทดสอบ")  # and loads its dictionary: elsewhere the first Thai text does (fiqa)
    gc.collect()
    row: dict[str, Any] = {"dataset": ds, "config": cfg, "mode": mode, "segmenter": seg}
    if mode == "mem":
        tracemalloc.start()
        ix = build(ds, data_dir, **CONFIGS[cfg])
        ix.search(texts[0])  # the lazy idf and length-norm caches
        return row | {"docs": len(ix), "index_mb": tracemalloc.get_traced_memory()[0] / 2**20}
    t0 = time.perf_counter()
    ix = build(ds, data_dir, **CONFIGS[cfg])
    row |= {"docs": len(ix), "build_s": time.perf_counter() - t0}
    for t in texts[:5]:
        ix.search(t)
    ms = []
    for t in texts:
        t0 = time.perf_counter()
        ix.search(t, k=10)
        ms.append(1000 * (time.perf_counter() - t0))
    ms.sort()
    n = len(ms)
    return row | {
        "ms_p50": ms[n // 2],
        "ms_p99": ms[min(n - 1, int(0.99 * n))],
        "load1": os.getloadavg()[0],
    }


def cost(args: argparse.Namespace) -> tuple[dict, dict]:
    """8: build, memory and search time of both configs on scifact, fiqa and MIRACL-th."""
    cells = []
    for ds in ("scifact", "fiqa", MIRACL):
        for cfg in CONFIGS:
            cell = {}
            for mode in ("time", "mem"):
                cmd = [
                    sys.executable,
                    __file__,
                    "--data-dir",
                    args.data_dir,
                    "--cost-cell",
                    ds,
                    cfg,
                    mode,
                ]
                out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
                cell |= json.loads(out.splitlines()[-1])
            del cell["mode"]
            cells.append(cell)
            print(
                f"  {ds:9s} {cfg:12s} {cell['docs']:6d} docs: build {cell['build_s']:5.1f} s, "
                f"{cell['index_mb']:6.1f} MB, search p50 {cell['ms_p50']:6.2f} ms, "
                f"p99 {cell['ms_p99']:6.2f} ms (load {cell['load1']:.1f})"
            )
    return {"cells": cells}, {}


def save(out: Path, name: str, summary: dict, rows: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}))
    path = out / "summary.json"
    merged = json.loads(path.read_text()) if path.exists() else {}
    merged["_about"] = (
        f"benchmarks/retrieve_bench.py on nrag {nrag.__version__}: means and paired-bootstrap "
        "95% CIs (1000 resamples, seed 0) per section; diff = mean(a - b)."
    )
    merged[name] = summary
    path.write_text(json.dumps(merged, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="nrag.retrieve benchmark (see the module docstring)")
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--out", type=Path, default=Path(".bench_cache/retrieve"))
    p.add_argument("--sections", nargs="*", choices=SECTIONS, default=list(SECTIONS))
    p.add_argument("--dense", type=Path, help="clean_bench phase-2 rows file (section 2)")
    p.add_argument("--no-pythainlp", action="store_true", help="section 5")
    p.add_argument("--full", action="store_true", help="section 4: the full MIRACL-th corpus")
    p.add_argument("--cost", action="store_true", help="section 8")
    p.add_argument("--cost-cell", nargs=3, help=argparse.SUPPRESS)
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]  # progress in a log
    if args.cost_cell:
        ds, cfg, mode = args.cost_cell
        if ds not in DATASETS or cfg not in CONFIGS or mode not in ("time", "mem"):
            p.error(f"--cost-cell: unknown {args.cost_cell}")  # an unknown BEIR name downloads
        print(json.dumps(cost_cell(args.data_dir, ds, cfg, mode)))
        return
    if args.dense and "quality" not in args.sections:
        p.error("--dense compares with the quality section: add it to --sections")
    assert Path(nrag.__file__).resolve().is_relative_to(ROOT), nrag.__file__
    seg = "pythainlp" if R._thai_segmenter() else "none (Thai by character bigrams)"
    print(f"nrag {nrag.__version__} from {nrag.__file__}; Thai segmenter: {seg}")
    if "thai" in args.sections:
        base_module()  # git and the cleaner checked now, not after the sections before it
    jobs = (
        ("quality", "quality" in args.sections, quality),
        ("thai", "thai" in args.sections, thai),
        ("no-pythainlp", args.no_pythainlp, nothai),
        ("full", args.full, full),
        ("session", "session" in args.sections, session),
        ("alone", "alone" in args.sections, alone),
        ("cost", args.cost, cost),
    )
    for name, wanted, fn in jobs:
        if wanted:
            print(f"\n== {name}")
            t0 = time.perf_counter()
            summary, rows = fn(args)
            save(args.out, name, summary, rows)
            print(f"  ({time.perf_counter() - t0:.0f} s, rows in {args.out / name}.json)")


if __name__ == "__main__":
    main()
