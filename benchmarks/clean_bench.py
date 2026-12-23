"""Does rule-based query cleaning help real embedders?

Phase 0 — does chat noise hurt?   arms: raw, noisy@level           (no nrag import)
Phase 2 — does to_query() help?   arms: + to_query(noisy@level), to_query(raw)
--conv  — does history carry-over help on TopiOCQA? (phase 2 only)
--conv-arms — which history to carry (research E3)? TopiOCQA turns after the first

Every cell (dataset x embedder) is scored with nDCG@10 (plus recall@10/100, MRR in the rows)
and judged by ``gates``. Embeddings are disk-cached in .bench_cache/ (gitignored): queries per
arm, corpus vectors per document text, so re-runs are free (with any --levels) and only new
texts cost money.

Usage:
    python benchmarks/clean_bench.py --phase 2 --conv --dry-run   # the price: no key (needs datasets/ already downloaded)
    OPENROUTER_API_KEY=... python benchmarks/clean_bench.py --phase 0
    OPENROUTER_API_KEY=... python benchmarks/clean_bench.py --phase 2 --conv
    OPENROUTER_API_KEY=... python benchmarks/clean_bench.py --phase 0 --datasets scifact \
        --limit-docs 200 --limit-queries 20            # smoke test, ~free
    python benchmarks/clean_bench.py --phase 2 --conv --models bm25 tfidf    # free, local, no key

Flags:
    --models M ...          OpenRouter model ids, or the local lexical retrievers bm25 / tfidf.
                            Model-card prefixes (bench_common.PREFIXES) are added to every arm;
                            English-only models (bench_common.LANGS) skip miracl-th.
    --verdict-models M ...  embedders the verdicts judge (default: --models)
    --datasets / --levels   scifact nfcorpus fiqa miracl-th / light medium heavy; also
                            th-forum th-health (real Thai posts, bench_common.load_mqa_th),
                            which need no added noise: give them an empty --levels
    --all-langs             run the English-only models on the Thai datasets too
    --noise-types T ...     greeting trailing emoji elongation (E2): one more noisy arm per type,
                            every query given exactly one element of it (noiser.noise_one, seeded
                            "{dataset}:{qid}:{type}"), plus to_query() of it in phase 2; reported
                            per type, never judged. Elongation leaves a query with nothing to
                            stretch unchanged: the report gives the share each type changed
    --conv-arms             E3 (implies --conv): on every TopiOCQA turn after the first, seven
                            query constructions (history_arms: none, trigger = rule 5, prev, all,
                            first_prev, oracle, pronoun), scored overall and split into
                            same-topic vs topic-switch turns by topic (bench_common.
                            load_topiocqa_topics: Topic, else the gold passage's title topic)
    --doc-noise LEVEL       none | light | heavy: messy documents (benchmarks/doc_noiser.py).
                            One fixed noise draw per document: across 4 draws, heavy noise on
                            scifact moved bm25 by ~0.01 and tfidf by ~0.02 nDCG@10, so gaps
                            under ~0.01 between doc variants are not resolved by one run
    --doc-proc PROC         none | to_document | normalize_markup, applied to every document
                            (after --doc-noise) before indexing or embedding
    --judge-doc-variant     verdicts judge this run's doc variant (default: the plain corpus)
    --dry-run               texts, est. tokens and USD per (model, dataset), total; then exit
    --cost-cap USD          the run stops before any call if the estimate exceeds it, and
                            mid-run once the spend would (default $5)
    --limit-docs / --limit-queries   smoke runs: rows kept out of the report and the gates
    --results PATH.jsonl    rows file, report next to it as .md (default: the canonical
                            benchmarks/clean_results.jsonl; point smoke and check runs elsewhere)

Per-query nDCG@10 of every row goes to a sidecar next to the rows (PATH.perq.jsonl, keyed by
the row's ``pq``), so the report prints paired-bootstrap 95% CIs (1000 resamples over
queries, seed 0) for noisy−raw and to_query(noisy)−noisy. Rows older than the sidecar show "—".

The API key is read from OPENROUTER_API_KEY only — never from argv or files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

# this checkout's nrag, never another one an editable install or site-packages would give
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lexical
from bench_common import (
    COST_CAP_USD,
    METRICS,
    MODELS,
    PREFIXES,
    _sha,
    dense_search,
    doc_store,
    embed_docs,
    embed_texts,
    estimate_tokens,
    load_beir_stdlib,
    load_miracl_th,
    load_mqa_th,
    load_topiocqa,
    load_topiocqa_topics,
    paired_ci,
    price_per_token,
    supports,
)
from doc_noiser import LEVELS as DOC_NOISE_LEVELS
from doc_noiser import noise_doc
from gates import (
    CLEAN_ARMS,
    EPS,
    MIN_GAP,
    build_cells,
    conv_verdict,
    latest_cleaner,
    latest_setup,
    verdict_lines,
)
from ir_metrics import evaluate_run, per_query
from lexical import LEXICAL, LexicalIndex
from noiser import NOISE_TYPES, noise, noise_one

HERE = Path(__file__).resolve().parent
RESULTS_JSONL = HERE / "clean_results.jsonl"
RESULTS_MD = HERE / "clean_results.md"
DATASETS = ("scifact", "nfcorpus", "fiqa", "miracl-th")
POSTS = ("th-forum", "th-health")  # real Thai posts, on request; not part of the verdicts
LEVELS = ("light", "medium", "heavy")
GATE_LEVEL = "medium"
PLAN = tuple(short for _, short in MODELS)  # the verdict is on both embedders
DOC_PROCS = ("none", "to_document", "normalize_markup")
PLAIN = ("none", "none")  # (doc_proc, doc_noise) of the corpus as published


def expected_cells(judged) -> set[tuple[str, str]]:
    """The (dataset, embedder) cells a verdict on ``judged`` embedders needs."""
    return {(d, e) for d in DATASETS for e in judged if supports(e, lang_of(d))}


def lang_of(dataset: str) -> str:
    return "th" if dataset in ("miracl-th", *POSTS) else "en"


def load(dataset: str, data_dir: str, limit_docs: int | None, limit_queries: int | None):
    if dataset == "miracl-th":
        corpus, queries, qrels = load_miracl_th(data_dir)
    elif dataset in POSTS:
        corpus, queries, qrels = load_mqa_th(dataset, data_dir)
    else:
        corpus, queries, qrels = load_beir_stdlib(dataset, data_dir)
    if limit_queries:
        keep = sorted(queries)[:limit_queries]
        queries = {q: queries[q] for q in keep}
        qrels = {q: qrels[q] for q in keep}
    if limit_docs:
        relevant = {d for q in qrels.values() for d in q if d in corpus}
        others = [d for d in sorted(corpus) if d not in relevant]
        keep_docs = relevant | set(others[: max(0, limit_docs - len(relevant))])
        corpus = {d: corpus[d] for d in corpus if d in keep_docs}
    return corpus, queries, qrels


def cleaner_fingerprint() -> str:
    """Hash of the rule sources, stored on every clean-arm row (see gates.build_cells)."""
    import nrag.cleaner

    src = Path(nrag.cleaner.__file__).parent
    h = hashlib.sha256()
    for name in ("cleaner.py", "rules.py", "lexicon.py"):
        h.update((src / name).read_bytes())
    return h.hexdigest()[:12]


def data_fingerprint(doc_ids, doc_texts, qids, queries, qrels) -> str:
    """The corpus as indexed or embedded (after --doc-noise/--doc-proc) and the query set."""
    return _sha([_sha(doc_ids), _sha(doc_texts), _sha(qids), _sha(queries),
                 json.dumps(qrels, sort_keys=True)])


def setup_fingerprint(data_fp: str, model: str) -> str:
    """Everything a row's score depends on besides its arm's queries, the noise and the
    cleaner: the data, the model, its prefixes, and a lexical retriever's code and
    parameters. Stored on every row; gates.latest_setup pairs only rows of one setup."""
    parts = [data_fp, model, *PREFIXES.get(model, ("", ""))]
    if model in LEXICAL:
        parts += [repr((lexical.K1, lexical.B)), Path(lexical.__file__).read_text("utf-8")]
    return _sha(parts)


def noisy_texts(dataset: str, lang: str, queries: dict, qids: list[str], level: str) -> list:
    """The noisy arm at a noise ``level`` or of one noise type, seeded per query."""
    one = noise_one if level in NOISE_TYPES else noise
    return [one(queries[q], level, lang, random.Random(f"{dataset}:{q}:{level}")) for q in qids]


E3_ARMS = ("none", "trigger", "prev", "all", "first_prev", "oracle", "pronoun")
# shortcut: Thai has no word boundaries, so its words match inside longer ones (เขา in
# เขาใหญ่); upgrade with a Thai word segmenter if a Thai conversational set appears
PRONOUN = re.compile(r"\b(?:it|that|this|they|them|those|these|its|their|he|she|him|his|her)\b"
                     # "there" as a place, not the existential "is there" / "there were"
                     r"|(?<!\bis )(?<!\bare )(?<!\bwas )(?<!\bwere )(?<!\bhas )(?<!\bhave )"
                     r"\bthere\b(?! (?:is|are|was|were|be|been)\b)"
                     r"|มัน|อันนี้|อันนั้น|ตัวนี้|ตัวนั้น|ที่นี่|เขา", re.IGNORECASE)


def history_arms(text: str, history: list[str], same_topic: bool, clean) -> dict[str, str]:
    """E3's query for one turn under each arm: ``clean`` is nrag's cleaner, ``history`` the
    previous user turns (oldest first), ``same_topic`` whether the dataset keeps the previous
    turn's topic. A first turn (no history) is to_query(text) under every arm."""
    cur = clean(text)
    if not history:
        return dict.fromkeys(E3_ARMS, cur)
    turns = [clean(h) for h in history]

    def join(*parts):
        return " ".join(p for p in parts if p)

    prev = join(turns[-1], cur)
    return {"none": cur, "trigger": clean(text, history=history), "prev": prev,
            "all": join(*turns, cur), "first_prev": join(*dict.fromkeys((turns[0], turns[-1])), cur),
            "oracle": prev if same_topic else cur,
            "pronoun": prev if PRONOUN.search(cur) else cur}


def previous_turn(qid: str) -> str:
    """TopiOCQA's "{conversation}_{turn}" id of the turn before ``qid``."""
    conv, turn = qid.rsplit("_", 1)
    return f"{conv}_{int(turn) - 1}"


def doc_text(doc: dict) -> str:
    return f"{doc.get('title', '')} {doc.get('text', '')}".strip()


def doc_proc_fn(name: str):
    if name == "none":
        return lambda t: t
    if name == "to_document":
        from nrag import to_document  # lazy: phase 0 on the plain corpus needs no nrag

        return to_document
    from nrag.rules import normalize, strip_markup

    return lambda t: strip_markup(normalize(t))


def corpus_texts(corpus: dict, doc_ids: list[str], dataset: str, doc_noise: str, proc) -> list:
    """What gets indexed or embedded: the document, made messy (seeded per doc), processed."""
    return [proc(doc_text(corpus[d]) if doc_noise == "none" else
                 noise_doc(corpus[d].get("title", ""), corpus[d].get("text", ""), doc_noise,
                           random.Random(f"{dataset}:{d}:{doc_noise}")))
            for d in doc_ids]


def doc_of(row: dict) -> tuple[str, str]:
    """A row's corpus variant; rows written before variants existed are the plain corpus."""
    return row.get("doc_proc", "none"), row.get("doc_noise", "none")


def _fmt(v) -> str:
    return "—" if v is None else f"{v:.4f}"


def render_md(rows: list[dict], judged=PLAN, doc=PLAIN, perq: dict | None = None) -> str:
    """The report: every embedder's scores per corpus variant; verdicts on the ``judged``
    embedders, and only on the ``doc`` variant (the plain corpus unless asked). ``perq``
    (``read_perq`` of the sidecar) adds paired-bootstrap 95% CIs where a row has one."""
    out = ["# Query cleaning benchmark", "",
           "nDCG@10 per cell (dataset x embedder). Gates are judged at **medium** noise. "
           "Generated by `benchmarks/clean_bench.py`; raw rows in "
           "`clean_results.jsonl`.", ""]
    for v in sorted({doc_of(r) for r in rows} | {doc}, key=lambda v: (v != doc, v)):
        out += [f"## Documents: doc_proc={v[0]}, doc_noise={v[1]}"
                f"{' (judged)' if v == doc else ''}", ""]
        out += _render_variant([r for r in rows if doc_of(r) == v], judged, v == doc,
                               perq or {})
    return "\n".join(out)


def _ci(perq: dict, a: str | None, b: str | None) -> str:
    """Paired delta of two rows' per-query scores (sidecar ids ``a`` - ``b``) with its
    bootstrap 95% CI; "—" when either row has none."""
    pa, pb = perq.get(a), perq.get(b)
    if not (pa and pb):
        return "—"
    d, lo, hi = paired_ci(pa, pb)
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def _render_variant(rows: list[dict], judged, judge: bool, perq: dict) -> list[str]:
    out: list[str] = []
    for level in (*LEVELS, *NOISE_TYPES):
        cells = build_cells(rows, level)
        if not cells:
            continue
        out += [f"### Noise {'level' if level in LEVELS else 'type'}: {level}", "",
                "| dataset | embedder | raw | noisy | to_query(noisy) | to_query(raw) | gap | recovery "
                "| noisy−raw (95% CI) | to_query(noisy)−noisy (95% CI) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for c in cells:
            gap, pq = c["raw"] - c["noisy"], c.get("pq", {})
            rec = ((c["clean_noisy"] - c["noisy"]) / gap
                   if "clean_noisy" in c and gap >= MIN_GAP - EPS else None)
            out.append(f"| {c['dataset']} | {c['embedder']} | {_fmt(c['raw'])} | "
                       f"{_fmt(c['noisy'])} | {_fmt(c.get('clean_noisy'))} | "
                       f"{_fmt(c.get('clean_raw'))} | {gap:+.4f} | "
                       f"{'—' if rec is None else f'{rec:.0%}'} | "
                       f"{_ci(perq, pq.get('noisy'), pq.get('raw'))} | "
                       f"{_ci(perq, pq.get('clean_noisy'), pq.get('noisy'))} |")
        if level in NOISE_TYPES:  # each row's own share of queries whose text differs from raw
            changed = {r["dataset"]: r["changed"] for r in latest_setup(rows)
                       if r["arm"] == "noisy" and r["level"] == level and "changed" in r}
            out += ["", "Queries changed by the noiser: "
                    + ", ".join(f"{d} {v:.0%}" for d, v in changed.items())]
        if judge and level == GATE_LEVEL:
            out += ["", f"Verdicts judge: {', '.join(judged)}", "",
                    *verdict_lines(cells, expected_cells(judged))]
        out.append("")
    conv = latest_setup([r for r in rows if r.get("dataset") == "topiocqa"])
    newest = latest_cleaner(conv)
    conv = [r for r in conv if r.get("cleaner") == newest
            or not (r["arm"] in CLEAN_ARMS or r["arm"].startswith("e3_"))]
    if conv:
        latest = {(r["embedder"], r["arm"]): r["metrics"]["ndcg@10"] for r in conv}
        embs = sorted({e for e, _ in latest})
        out += ["### History carry-over (TopiOCQA, subsampled corpus)", "",
                "| embedder | raw | clean (no history) | clean (with history) |",
                "|---|---:|---:|---:|"]
        for e in embs:
            out.append(f"| {e} | {_fmt(latest.get((e, 'raw')))} | "
                       f"{_fmt(latest.get((e, 'clean_nohist')))} | "
                       f"{_fmt(latest.get((e, 'clean_hist')))} |")
        need = set(judged)
        w = {e: latest[(e, "clean_hist")] for e in need if (e, "clean_hist") in latest}
        wo = {e: latest[(e, "clean_nohist")] for e in need if (e, "clean_nohist") in latest}
        if judge and need <= w.keys() and need <= wo.keys():
            out += ["", f"**Rule 5 verdict:** `{'keep' if conv_verdict(w, wo) else 'drop'}`"]
        elif judge:
            out += ["", f"**Rule 5 verdict:** incomplete, needs {', '.join(sorted(need))}"]
        out.append("")
    e3 = {(r["embedder"], r["arm"][3:]): r for r in conv if r["arm"].startswith("e3_")}
    if e3:
        r = next(iter(e3.values()))
        n, same, switch = r["n_queries"], r["split"]["same"]["n"], r["split"]["switch"]["n"]
        out += ["### History arms (E3, TopiOCQA turns after the first)", "",
                f"n = {n} (same topic {same}, switch {switch}): a turn is same-topic when its "
                "topic equals the previous turn's (the Topic field; on UNANSWERABLE turns, where it "
                "is empty, the topic in the gold passage's title).", "",
                "| embedder | arm | nDCG@10 | same | switch | MRR | same | switch "
                "| R@100 | same | switch | nDCG@10 − none (95% CI) |", "|---|---|" + "---:|" * 10]
        for e, a in sorted(e3, key=lambda k: (k[0], E3_ARMS.index(k[1]))):
            r, none = e3[e, a], e3.get((e, "none"), {})
            ci = _ci(perq, r.get("pq"), none.get("pq"))
            out.append(f"| {e} | {a} | " + " | ".join(
                _fmt(x[m]) for m in ("ndcg@10", "mrr", "recall@100")
                for x in (r["metrics"], r["split"]["same"], r["split"]["switch"])) + f" | {ci} |")
        out.append("")
    return out


def lexical_run(index: LexicalIndex, texts: list[str], doc_ids: list[str], qids: list[str],
                k: int = 100) -> dict[str, dict[str, float]]:
    """The run ``LexicalIndex.run`` scores, kept for per-query scores; a repeated text is
    searched once."""
    hits: dict[str, list] = {}
    run = {}
    for qid, t in zip(qids, texts, strict=True):
        if t not in hits:
            hits[t] = index.search(t, k)
        run[qid] = {doc_ids[i]: s for i, s in hits[t]}
    return run


def cost_estimate(plan, cache: Path) -> tuple[list[str], float]:
    """Per (model, dataset): texts, texts still to embed, and their estimated tokens and USD.

    No network. Corpus texts already in the per-document cache are free; every unique query
    text is counted (queries are a sliver of the cost). Lexical models cost nothing.
    """
    lines = [f"{'model':<40} {'dataset':<10} {'texts':>8} {'to_embed':>9} {'est_tokens':>12} "
             f"{'est_usd':>11}"]
    total = 0.0
    for job, model in plan:
        q_pre, d_pre = PREFIXES.get(model, ("", ""))
        docs = [d_pre + t for t in job["doc_texts"]]
        queries = {q_pre + t for _, _, texts, _ in job["arms"] for t in texts}
        new: list[str] = []
        if model not in LEXICAL:
            stored = doc_store(cache, model, job["dataset"])
            new = [t for t in set(docs) if _sha([t]) not in stored] + sorted(queries)
        tokens = sum(map(estimate_tokens, new))
        usd = tokens * price_per_token(model) if new else 0.0
        total += usd
        lines.append(f"{model:<40} {job['dataset']:<10} {len(docs) + len(queries):>8} "
                     f"{len(new):>9} {tokens:>12,.0f} {f'${usd:.6f}':>11}")
    lines.append(f"{'total':<40} {'':<10} {'':>8} {'':>9} {'':>12} {f'${total:.6f}':>11}")
    return lines, total


def perq_path(results: Path) -> Path:
    """The sidecar of per-query nDCG@10 next to a rows file: one line per distinct ``pq``."""
    return results.with_suffix(".perq.jsonl")


def read_perq(path: Path) -> dict[str, dict[str, float]]:
    """``pq`` id -> {query id: nDCG@10}, from a sidecar (empty if there is none)."""
    return {d["pq"]: d["ndcg@10"] for d in read_rows(path)}


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--phase", type=int, choices=(0, 2), required=True)
    ap.add_argument("--datasets", nargs="*", choices=DATASETS + POSTS, default=list(DATASETS))
    ap.add_argument("--levels", nargs="*", choices=LEVELS, default=list(LEVELS))
    ap.add_argument("--all-langs", action="store_true",
                    help="run English-only models on Thai too (never judged)")
    ap.add_argument("--noise-types", nargs="+", choices=NOISE_TYPES, default=[],
                    help="E2: one noisy arm per type, exactly one element per query")
    ap.add_argument("--models", nargs="+", default=[m for m, _ in MODELS],
                    help="OpenRouter embedding model ids, or the free local retrievers "
                         f"{' / '.join(LEXICAL)}")
    ap.add_argument("--verdict-models", nargs="+", default=None,
                    help="embedders the verdicts judge (default: --models)")
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--limit-queries", type=int, default=None)
    ap.add_argument("--conv", action="store_true", help="TopiOCQA history arm (phase 2)")
    ap.add_argument("--conv-arms", action="store_true",
                    help="E3 history arms on TopiOCQA turns after the first (implies --conv)")
    ap.add_argument("--doc-proc", choices=DOC_PROCS, default="none",
                    help="process every corpus document before indexing/embedding")
    ap.add_argument("--doc-noise", choices=("none", *DOC_NOISE_LEVELS), default="none",
                    help="make every corpus document messy first (benchmarks/doc_noiser.py)")
    ap.add_argument("--judge-doc-variant", action="store_true",
                    help="verdicts judge this run's --doc-proc/--doc-noise rows "
                         "(default: the plain corpus)")
    ap.add_argument("--results", default=None,
                    help="rows file (.jsonl); the report is written next to it as .md "
                         "(default: benchmarks/clean_results.jsonl, the canonical report)")
    ap.add_argument("--data-dir", default=str(HERE.parent / "datasets"))
    ap.add_argument("--cache", default=str(HERE.parent / ".bench_cache"))
    ap.add_argument("--cost-cap", type=float, default=COST_CAP_USD,
                    help="USD for this run: checked against the estimate before any call, "
                         "then against the spend after every batch")
    ap.add_argument("--dry-run", action="store_true",
                    help="print texts, est. tokens and USD per (model, dataset), then exit: "
                         "no key (needs the datasets already downloaded)")
    args = ap.parse_args()
    if args.dry_run:
        os.environ["HF_HUB_OFFLINE"] = "1"  # the MIRACL/TopiOCQA loaders read local files only

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()  # a pasted key may carry \r or a space
    if not key and not args.dry_run and any(m not in LEXICAL for m in args.models):
        print("error: OPENROUTER_API_KEY not set — refusing to run (no embedding calls made).",
              file=sys.stderr)
        return 2
    args.conv = args.conv or args.conv_arms
    if args.conv and args.phase != 2:
        ap.error("--conv needs --phase 2 (it measures to_query() with and without history)")

    results = Path(args.results) if args.results else RESULTS_JSONL
    report = results.with_suffix(".md") if args.results else RESULTS_MD
    cleaner = fingerprint = None
    if args.phase == 2:
        from nrag.cleaner import Cleaner  # lazy: phase 0 must not depend on nrag

        cleaner, fingerprint = Cleaner(), cleaner_fingerprint()

    names = dict(MODELS)
    proc = doc_proc_fn(args.doc_proc)
    judge_doc = (args.doc_proc, args.doc_noise) if args.judge_doc_variant else PLAIN
    judged = [names.get(m, m) for m in args.verdict_models or args.models]
    cache = Path(args.cache)
    limit_tag = ((f"_d{args.limit_docs}" if args.limit_docs else "")
                 + (f"_q{args.limit_queries}" if args.limit_queries else ""))
    today = time.strftime("%Y-%m-%d")
    spent = 0.0
    new_rows: list[dict] = []

    def scorer(model, dataset, doc_texts, doc_ids, qids):
        """``score(texts, known, kind) -> run`` against this corpus, lexical or dense."""
        nonlocal spent
        if model in LEXICAL:  # free and local: no key, no cache
            index = LexicalIndex(model, doc_texts)
            return lambda texts, known, kind: lexical_run(index, texts, doc_ids, qids)
        q_pre, d_pre = PREFIXES.get(model, ("", ""))
        emb_c, fresh = embed_docs(model, [d_pre + t for t in doc_texts], key=key, cache=cache,
                                  dataset=dataset, cost_cap=args.cost_cap - spent)
        spent += fresh

        def score(texts, known, kind):
            nonlocal spent
            emb_q, fresh = embed_texts(model, [q_pre + t for t in texts], known, key=key,
                                       cache=cache, dataset=dataset, kind=kind,
                                       cost_cap=args.cost_cap - spent)
            spent += fresh
            return dense_search(emb_c, emb_q, doc_ids, qids)
        return score

    side = perq_path(results)
    side_ids = set(read_perq(side))

    def emit(row: dict, noise_fp: dict, perq: dict[str, float],
             hits: dict[str, dict[str, float]]) -> None:
        row["pq"] = _sha([json.dumps([perq, hits], sort_keys=True)])  # content id: repeats share a line
        if row["pq"] not in side_ids:
            side_ids.add(row["pq"])
            side.parent.mkdir(parents=True, exist_ok=True)
            with side.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"pq": row["pq"], "ndcg@10": perq, **hits}) + "\n")
        if row["arm"] in CLEAN_ARMS or row["arm"].startswith("e3_"):
            row["cleaner"] = fingerprint
        if row["level"]:  # noisy and to_query(noisy): which noise they measured (gates.build_cells)
            row["noiser"] = noise_fp[row["level"]]
        row["doc_proc"], row["doc_noise"] = args.doc_proc, args.doc_noise
        new_rows.append(row)
        results.parent.mkdir(parents=True, exist_ok=True)
        with results.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        lvl = row["level"] or "-"
        print(f"  {row['dataset']:<10} {row['embedder']:<10} {lvl:<7} {row['arm']:<12} "
              f"nDCG@10={row['metrics']['ndcg@10']:.4f}", file=sys.stderr)

    jobs: list[dict] = []  # every text to index or embed, built before anything is spent
    for dataset in args.datasets:
        lang = lang_of(dataset)
        corpus, queries, qrels = load(dataset, args.data_dir, args.limit_docs, args.limit_queries)
        doc_ids = list(corpus)
        qids = list(queries)
        # Order matters for the text-keyed reuse in embed_texts: raw and noisy arms first, so
        # their cached matrices are identical in Phase 0 and Phase 2.
        arms: list[tuple[str, str | None, list[str]]] = [("raw", None, [queries[q] for q in qids])]
        # types after the levels: new arms never reorder cached ones
        arms += [("noisy", level, noisy_texts(dataset, lang, queries, qids, level))
                 for level in (*args.levels, *args.noise_types)]
        noise_fp = {level: _sha(texts) for arm, level, texts in arms if arm == "noisy"}
        if cleaner is not None:
            arms += [("clean_noisy", level, [cleaner(t) for t in texts])
                     for arm, level, texts in list(arms) if arm == "noisy"]
            arms.append(("clean_raw", None, [cleaner(queries[q]) for q in qids]))
        doc_texts = corpus_texts(corpus, doc_ids, dataset, args.doc_noise, proc)
        jobs.append({"dataset": dataset, "lang": lang, "doc_ids": doc_ids,
                     "doc_texts": doc_texts, "qids": qids, "qrels": qrels,
                     "limited": bool(limit_tag), "noise_fp": noise_fp,
                     "data_fp": data_fingerprint(doc_ids, doc_texts, qids, arms[0][2], qrels),
                     "arms": [(arm, level, texts, f"q_{arm}{'_' + level if level else ''}"
                                                  f"{limit_tag}") for arm, level, texts in arms]})

    if args.conv:
        corpus, turns, qrels = load_topiocqa(args.data_dir)
        doc_ids = list(corpus)
        qids = list(turns)[: args.limit_queries or None]
        conv_arms = [("raw", [turns[q][0] for q in qids]),
                     ("clean_nohist", [cleaner(turns[q][0]) for q in qids]),
                     ("clean_hist", [cleaner(turns[q][0], history=turns[q][1]) for q in qids])]
        doc_texts = corpus_texts(corpus, doc_ids, "topiocqa", args.doc_noise, proc)
        conv_qrels = {q: qrels[q] for q in qids}
        turn_texts = [json.dumps(turns[q], ensure_ascii=False) for q in qids]  # with history
        e3 = None
        if args.conv_arms:  # after rule 5's arms: their cached query vectors stay as they are
            topic = load_topiocqa_topics(args.data_dir)
            later = [q for q in qids if turns[q][1]]
            same = {q for q in later if topic.get(q) == topic.get(previous_turn(q))}
            built = [history_arms(*turns[q], q in same, cleaner) for q in qids]
            conv_arms += [(f"e3_{a}", [b[a] for b in built]) for a in E3_ARMS]
            e3 = {"later": later, "same": [q for q in later if q in same],
                  "switch": [q for q in later if q not in same]}
        jobs.append({"dataset": "topiocqa", "lang": "en", "doc_ids": doc_ids,
                     "doc_texts": doc_texts, "qids": qids, "qrels": conv_qrels,
                     "limited": bool(args.limit_queries), "noise_fp": {},
                     "data_fp": data_fingerprint(doc_ids, doc_texts, qids, turn_texts,
                                                 conv_qrels),
                     "e3": e3, "arms": [(arm, None, texts, f"q_{arm}_n{len(qids)}")
                                        for arm, texts in conv_arms]})

    plan = []
    for job in jobs:
        for model in args.models:
            if args.all_langs or supports(model, job["lang"]):
                plan.append((job, model))
            else:
                print(f"  skip {model} on {job['dataset']}: not trained for {job['lang']}",
                      file=sys.stderr)
    lines, estimate = cost_estimate(plan, cache)
    print("\n".join(lines))
    if args.dry_run:
        return 0
    if estimate > args.cost_cap:
        print(f"error: estimated ${estimate:.6f} exceeds --cost-cap ${args.cost_cap:.6f}; "
              "nothing embedded.", file=sys.stderr)
        return 2

    for job, model in plan:
        score = scorer(model, job["dataset"], job["doc_texts"], job["doc_ids"], job["qids"])
        # text -> vector per level, each seeded with the raw arm's: identical strings share a
        # vector within a level, and a level's cache never depends on which others ran
        by_level: dict = {}
        setup = setup_fingerprint(job["data_fp"], model)
        noisy = {level: texts for arm, level, texts, _ in job["arms"] if arm == "noisy"}
        for arm, level, texts, kind in job["arms"]:
            known = by_level.setdefault(level, dict(by_level.get(None, {})))
            run = score(texts, known, kind)
            # the arm's own input: to_query(noisy) cleans that level's noisy queries
            src = noisy[level] if arm == "clean_noisy" else job["arms"][0][2]
            qrels, n_queries, extra = job["qrels"], len(job["qids"]), {}
            if arm.startswith("e3_"):  # turns after the first, split by topic
                qrels = {q: job["qrels"][q] for q in job["e3"]["later"]}
                n_queries = len(qrels)
                extra["split"] = {s: {**evaluate_run({q: qrels[q] for q in job["e3"][s]}, run,
                                                     METRICS), "n": len(job["e3"][s])}
                                  for s in ("same", "switch")}
            emit({"phase": args.phase, "dataset": job["dataset"], "lang": job["lang"],
                  "embedder": names.get(model, model), "model": model, "level": level,
                  "arm": arm, "n_queries": n_queries, "n_docs": len(job["doc_ids"]),
                  "limited": job["limited"], "metrics": evaluate_run(qrels, run, METRICS),
                  "setup": setup, "date": today,
                  "changed": sum(t != r for t, r in zip(texts, src, strict=True)) / len(src),
                  **extra}, job["noise_fp"], per_query(qrels, run),
                 {m: per_query(qrels, run, m) for m in ("hit@1", "hit@3")})

    # limited smoke runs never feed the report or the gates
    rows = [r for r in read_rows(results) if not r.get("limited")]
    report.write_text(render_md(rows, judged, judge_doc, read_perq(side)), encoding="utf-8")
    print(f"\nspent this run: ~${spent:.4f}", file=sys.stderr)
    if any(r.get("limited") for r in new_rows):
        print("limited (smoke) run: rows are excluded from the report and the gates")
    # judged on every non-limited row so far, the same source as the report
    print(f"verdicts judge: {', '.join(judged)} on doc_proc={judge_doc[0]}, "
          f"doc_noise={judge_doc[1]}")
    rows = [r for r in rows if doc_of(r) == judge_doc]
    for line in verdict_lines(build_cells(rows, GATE_LEVEL), expected_cells(judged)):
        print(line.replace("**", "").replace("`", ""))
    print(f"wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
