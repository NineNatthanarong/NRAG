"""Iterate on a cleaner: a variant against a baseline on bm25 and tfidf, in minutes.

Arms per (dataset, retriever, noise): raw, noisy, variant(noisy), variant(raw),
baseline(noisy), baseline(raw). The noise is clean_bench's (same seeds), so raw and noisy
equal its rows. Per row, nDCG@10 per arm and:
    recovery  (variant(noisy) - noisy) / (raw - noisy); "—" when the gap is under gates.MIN_GAP
    harm      variant(raw) - raw
    changed   share of noisy / raw queries whose text the variant changed
    CIs       paired-bootstrap 95% (1000 resamples over queries, seed 0) for
              variant(noisy) - baseline(noisy) and variant(raw) - raw

Usage:
    python benchmarks/variant_bench.py                    # nrag.to_query vs itself: deltas are 0
    python benchmarks/variant_bench.py --variant my_rules:clean --noise-types elongation
    OPENROUTER_API_KEY=... python benchmarks/variant_bench.py --models bm25 baai/bge-m3

--variant / --baseline take module:callable, a str -> str cleaner (default nrag:to_query). This
checkout's nrag comes first on sys.path and the working directory last. A dense model reuses
the corpus vectors clean_bench cached and its raw and noisy query vectors where it cached
them (read only), and embeds the other queries only, through bench_common's capped client
(--cost-cap, one budget for the run); a dataset whose corpus is not fully cached is skipped,
never embedded. The key is read from OPENROUTER_API_KEY only.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # this checkout's nrag, as clean_bench does
sys.path.append(os.getcwd())   # a variant module next to where the bench is run

import numpy as np  # noqa: E402
from bench_common import (  # noqa: E402
    PREFIXES,
    _sha,
    cache_dir,
    dense_search,
    doc_store,
    embed_texts,
    paired_ci,
    supports,
)
from clean_bench import DATASETS, LEVELS, doc_text, lang_of, lexical_run, load, noisy_texts  # noqa: E402
from gates import EPS, MIN_GAP  # noqa: E402
from ir_metrics import per_query  # noqa: E402
from lexical import LEXICAL, LexicalIndex  # noqa: E402
from noiser import NOISE_TYPES  # noqa: E402

COLUMNS = ("raw", "noisy", "variant(noisy)", "variant(raw)", "baseline(noisy)", "baseline(raw)")


def load_callable(spec: str):
    """``module:attr`` -> the callable it names; exits with a message otherwise."""
    mod, _, attr = spec.partition(":")
    if not (mod and attr):
        raise SystemExit(f"error: {spec!r} is not module:callable")
    try:
        fn = getattr(importlib.import_module(mod), attr)
    except (ImportError, AttributeError) as e:
        raise SystemExit(f"error: cannot load {spec!r}: {e}") from None
    if not callable(fn):
        raise SystemExit(f"error: {spec!r} is not callable")
    return fn


def cached_queries(cache: Path, model: str, dataset: str, kind: str, texts: list[str]) -> dict:
    """clean_bench's cached vectors of query arm ``kind`` (text -> vector) if they are of
    exactly ``texts``, else {}. Read only: a write under its kinds could replace paid vectors."""
    cdir = cache_dir(cache, model, dataset)
    try:
        meta = json.loads((cdir / f"meta_{kind}.json").read_text())
        if meta.get("n") == len(texts) and meta.get("texts_sha") == _sha(texts):
            return dict(zip(texts, np.load(cdir / f"matrix_{kind}.npy"), strict=True))
    except (OSError, ValueError):  # not cached, or a run of it still in progress
        pass
    return {}


def _fmt_ci(ci) -> str:
    d, lo, hi = ci
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variant", default="nrag:to_query", help="module:callable, str -> str")
    ap.add_argument("--baseline", default="nrag:to_query", help="module:callable, str -> str")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--level", choices=LEVELS, default="medium")
    ap.add_argument("--noise-types", nargs="+", choices=NOISE_TYPES, default=[])
    ap.add_argument("--models", nargs="+", default=list(LEXICAL),
                    help="bm25 / tfidf, or OpenRouter ids whose corpus clean_bench cached")
    ap.add_argument("--data-dir", default=str(ROOT / "datasets"))
    ap.add_argument("--cache", default=str(ROOT / ".bench_cache"))
    ap.add_argument("--cost-cap", type=float, default=0.25,
                    help="USD for the whole run (query embeddings only)")
    args = ap.parse_args(argv)

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key and any(m not in LEXICAL for m in args.models):
        print("error: OPENROUTER_API_KEY not set — refusing to run (no embedding calls made).",
              file=sys.stderr)
        return 2
    variant, baseline = load_callable(args.variant), load_callable(args.baseline)
    import nrag

    for name, spec, fn in (("variant", args.variant, variant),
                           ("baseline", args.baseline, baseline)):
        mod = sys.modules.get(getattr(fn, "__module__", None) or "")
        print(f"{name} {spec} ({getattr(mod, '__file__', None) or 'built-in'})")
    print(f"nrag {nrag.__file__}\n")
    print("| dataset | model | noise | " + " | ".join(COLUMNS) + " | recovery | harm | "
          "changed noisy / raw | variant(noisy)−baseline(noisy) (95% CI) | "
          "variant(raw)−raw (95% CI) |")
    print("|---|---|---|" + "---:|" * (len(COLUMNS) + 5))

    cache, spent = Path(args.cache), 0.0
    noises = [args.level, *args.noise_types]
    for dataset in args.datasets:
        lang = lang_of(dataset)
        corpus, queries, qrels = load(dataset, args.data_dir, None, None)
        doc_ids, qids = list(corpus), list(queries)
        doc_texts = [doc_text(corpus[d]) for d in doc_ids]
        texts = {"raw": [queries[q] for q in qids]}
        texts |= {n: noisy_texts(dataset, lang, queries, qids, n) for n in noises}
        cleaned = {(name, n): [fn(t) for t in texts[n]] for name, fn in
                   (("variant", variant), ("baseline", baseline)) for n in ("raw", *noises)}
        for model in args.models:
            if not supports(model, lang):
                print(f"  skip {model} on {dataset}: not trained for {lang}", file=sys.stderr)
                continue
            if model in LEXICAL:
                index = LexicalIndex(model, doc_texts)

                def search(ts, level, index=index):
                    return lexical_run(index, ts, doc_ids, qids)
            else:
                q_pre, d_pre = PREFIXES.get(model, ("", ""))
                store = doc_store(cache, model, dataset)
                shas = [_sha([d_pre + t]) for t in doc_texts]
                if not all(s in store for s in shas):
                    print(f"  skip {model} on {dataset}: corpus not fully cached (run "
                          "clean_bench first); nothing embedded", file=sys.stderr)
                    continue
                emb_c, paid = np.stack([store[s] for s in shas]), {}
                # clean_bench's vectors, as it keeps them: its raw arm holds the unique raw
                # texts, each noise's arm that noise's unique texts that are not raw
                raw = sorted({q_pre + t for t in texts["raw"]})
                own = {n: cached_queries(cache, model, dataset, f"q_noisy_{n}",
                                         sorted({q_pre + t for t in texts[n]} - set(raw)))
                       for n in noises}
                own[None] = cached_queries(cache, model, dataset, "q_raw", raw)

                def search(ts, level, emb_c=emb_c, paid=paid, own=own, q_pre=q_pre,
                           model=model):
                    nonlocal spent
                    known = {**paid, **own[None], **own[level]}  # clean_bench's win
                    ts = [q_pre + t for t in ts]
                    new = sorted({t for t in ts if t not in known})
                    emb_q, fresh = embed_texts(model, ts, known, key=key, cache=cache,
                                               dataset=dataset, kind=f"vb_{_sha(new)}",
                                               cost_cap=args.cost_cap - spent)
                    paid.update((t, known[t]) for t in new)  # each new text paid once
                    spent += fresh
                    return dense_search(emb_c, emb_q, doc_ids, qids)

            score = {}

            def pq(arm, ts, level):
                if arm not in score:
                    score[arm] = per_query(qrels, search(ts, level))
                return score[arm]

            for n in noises:
                arm = {"raw": pq("raw", texts["raw"], None), "noisy": pq(n, texts[n], n)}
                for name in ("variant", "baseline"):
                    arm[f"{name}(noisy)"] = pq((name, n), cleaned[name, n], n)
                    arm[f"{name}(raw)"] = pq((name, "raw"), cleaned[name, "raw"], None)
                mean = {a: sum(v.values()) / len(v) for a, v in arm.items()}
                gap = mean["raw"] - mean["noisy"]
                rec = ((mean["variant(noisy)"] - mean["noisy"]) / gap
                       if gap >= MIN_GAP - EPS else None)
                changed = [sum(c != t for c, t in zip(cleaned["variant", x], texts[x],
                                                      strict=True)) / len(qids)
                           for x in (n, "raw")]
                print(f"| {dataset} | {model} | {n} | "
                      + " | ".join(f"{mean[c]:.4f}" for c in COLUMNS)
                      + f" | {'—' if rec is None else f'{rec:.0%}'} | "
                      f"{mean['variant(raw)'] - mean['raw']:+.4f} | "
                      f"{changed[0]:.0%} / {changed[1]:.0%} | "
                      f"{_fmt_ci(paired_ci(arm['variant(noisy)'], arm['baseline(noisy)']))} | "
                      f"{_fmt_ci(paired_ci(arm['variant(raw)'], arm['raw']))} |", flush=True)
    if spent:
        print(f"\nspent this run: ~${spent:.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
