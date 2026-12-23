"""NRAG's history rule on MTRAG and MTRAG-UN conversations (docs/conversation-holdout-plan.md).

    python benchmarks/mtrag_bench.py --data-dir datasets/mtrag --domains clapnq fiqa

--data-dir is a checkout of IBM/mt-rag-benchmark at e0970de1 (corpora stay zipped).
--rewrites DIR adds every DIR/<arm>.jsonl ({"id", "text"} per line) as an arm.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clean_bench import history_arms  # noqa: E402
from ir_metrics import per_query  # noqa: E402
from lexical import LexicalIndex  # noqa: E402

from nrag import to_query  # noqa: E402
from nrag.retrieve import Index  # noqa: E402

DOMAINS = ("cloud", "govt", "clapnq", "fiqa")
SETS = {"MTRAG": "mtrag-human", "MTRAG-UN": "mtragun-human"}
METRICS = ("ndcg@10", "recall@10", "hit@5")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def load_corpus(root: Path, domain: str) -> dict[str, dict]:
    with zipfile.ZipFile(root / f"corpora/passage_level/{domain}.jsonl.zip") as z:
        with z.open(f"{domain}.jsonl") as fh:
            return {d["_id"]: d for d in map(json.loads, fh)}


def load_turns(root: Path, name: str, domain: str) -> dict[str, dict]:
    """Scored turns by id: q, hist (earlier user messages), dialog, rel, ref, conv, human."""
    folder = root / SETS[name]
    qrels = folder / (f"retrieval_tasks/{domain}/qrels/dev.tsv" if name == "MTRAG"
                      else f"retrieval_tasks/qrels/{domain}.tsv")
    rel: dict[str, dict[str, int]] = {}
    for line in qrels.read_text(encoding="utf-8").splitlines()[1:]:
        q, d, s = line.split("\t")
        rel.setdefault(q, {})[d] = int(s)
    human = {}
    if name == "MTRAG":
        human = {r["_id"]: r["text"].removeprefix("|user|:").strip()
                 for r in read_jsonl(folder / f"retrieval_tasks/{domain}/{domain}_rewrite.jsonl")}
    turns = {}
    for t in read_jsonl(folder / "generation_tasks/reference.jsonl"):
        if t["task_id"] not in rel:
            continue
        said = [m["text"] for m in t["input"] if m["speaker"] == "user"]
        turns[t["task_id"]] = {
            "q": said[-1], "hist": said[:-1], "rel": rel[t["task_id"]],
            "dialog": [(m["speaker"], m["text"]) for m in t["input"]],
            "ref": t["targets"][0]["text"], "human": human.get(t["task_id"]),
            "oracle": [c["text"] for c in t["contexts"]],
            "conv": " ".join(said[0].lower().split()),  # same opening question = one conversation
        }
    assert turns.keys() == rel.keys(), f"{name} {domain}: turns without a conversation"
    return turns


def arms_of(t: dict) -> dict[str, str]:
    a = history_arms(t["q"], t["hist"], True, lambda s, history=None: to_query(s, history=history))
    out = {"raw": t["q"], "none": a["none"], "pronoun": a["pronoun"], "nrag": a["trigger"],
           "first_prev": a["first_prev"], "all": a["all"]}
    if t["human"]:
        out["human"] = t["human"]
    return out


def boot(deltas: list[np.ndarray], convs: list[str], n: int = 10_000) -> np.ndarray:
    """Turn-weighted mean of each delta (row) per resample of whole conversations."""
    names = {c: i for i, c in enumerate(dict.fromkeys(convs))}
    at = np.array([names[c] for c in convs])
    size = np.bincount(at)
    idx = np.random.default_rng(0).integers(0, len(size), (n, len(size)))
    return np.array([np.bincount(at, weights=d)[idx].sum(1) / size[idx].sum(1) for d in deltas])


def compare(a: dict[str, float], b: dict[str, float], turns: dict[str, dict]) -> dict:
    assert a.keys() == b.keys() == turns.keys(), "arms scored different turns"
    d = np.array([a[q] - b[q] for q in turns])
    lo, hi = np.percentile(boot([d], [t["conv"] for t in turns.values()])[0], [2.5, 97.5])
    return {"diff": round(float(d.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
            "better": int((d >= 0.1).sum()), "worse": int((d <= -0.1).sum()), "n": len(d)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--domains", nargs="+", choices=DOMAINS, required=True)
    ap.add_argument("--rewrites", type=Path)
    ap.add_argument("--index", action="store_true", help="also score nrag.retrieve.Index")
    ap.add_argument("--out", type=Path, required=True, help="per-turn scores, JSON")
    args = ap.parse_args()

    extra = {}
    for f in sorted(args.rewrites.glob("*.jsonl")) if args.rewrites else ():
        extra[f.stem] = {r["id"]: r["text"] for r in read_jsonl(f)}
    result: dict = {}
    for domain in args.domains:
        corpus = load_corpus(args.data_dir, domain)
        ids = list(corpus)
        texts = [f"{corpus[d].get('title') or ''} {corpus[d]['text']}".strip() for d in ids]
        bm25 = LexicalIndex("bm25", texts)
        searchers = {"bm25": lambda q, ix=bm25, ids=ids: {ids[i]: s for i, s in ix.search(q, 10)}}
        if args.index:
            index = Index()
            index.add([corpus[d]["text"] for d in ids], ids,
                      titles=[corpus[d].get("title") or "" for d in ids])
            searchers["index"] = lambda q, ix=index: dict(ix.search(q, k=10))
        for name in SETS:
            turns = load_turns(args.data_dir, name, domain)
            queries = {q: arms_of(t) for q, t in turns.items()}
            for arm, texts_of in extra.items():
                if missing := turns.keys() - texts_of.keys():
                    raise SystemExit(f"{arm}: {len(missing)} turns of {name} {domain} missing")
                for q in turns:
                    queries[q][arm] = texts_of[q]
            rel = {q: t["rel"] for q, t in turns.items()}
            for kind, search in searchers.items():
                seen: dict[str, dict] = {}  # most arms leave most messages alike: search once
                for arm in next(iter(queries.values())):
                    if kind == "index" and arm in ("raw", "first_prev", "all"):
                        continue  # raw equals none there; the ungated arms are BM25 only
                    for text in {queries[q][arm] for q in turns} - seen.keys():
                        seen[text] = search(text)
                    run = {q: seen[queries[q][arm]] for q in turns}
                    key = f"{name}|{domain}|{kind}|{arm}"
                    result[key] = {m: per_query(rel, run, m) for m in METRICS}
                    result[key]["top5"] = {q: list(r)[:5] for q, r in run.items()}
                    result[key]["query"] = {q: queries[q][arm] for q in turns}
    args.out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    report(result, args.data_dir, args.domains)
    return 0


def report(result: dict, root: Path, domains: list[str]) -> None:
    for name in SETS:
        turns = {q: t for d in domains for q, t in load_turns(root, name, d).items()}
        later = {q: t for q, t in turns.items() if t["hist"]}
        for kind in dict.fromkeys(k.split("|")[2] for k in result):
            arms = list(dict.fromkeys(k.split("|")[3] for k in result
                                      if k.startswith(name + "|") and f"|{kind}|" in k))

            def scores(arm, metric, only, kind=kind, name=name):
                return {q: result[f"{name}|{d}|{kind}|{arm}"][metric][q]
                        for d in domains for q in result[f"{name}|{d}|{kind}|{arm}"][metric] if q in only}

            print(f"\n{name} {'+'.join(domains)} {kind}: {len(later)} follow-ups, "
                  f"{len({t['conv'] for t in later.values()})} conversations")
            for arm in arms:
                row = [np.mean(list(scores(arm, m, later).values())) for m in METRICS]
                every = np.mean(list(scores(arm, "ndcg@10", turns).values()))
                c = compare(scores(arm, "ndcg@10", later), scores("none", "ndcg@10", later), later)
                print(f"  {arm:12} ndcg {row[0]:.4f} recall {row[1]:.4f} hit5 {row[2]:.4f} "
                      f"(all turns {every:.4f})  vs none {c['diff']:+.4f} {c['ci']} "
                      f"+{c['better']}/-{c['worse']}")
            for other in ("pronoun", "llm"):
                if other in arms:
                    print(f"  nrag - {other}:", compare(scores("nrag", "ndcg@10", later),
                                                       scores(other, "ndcg@10", later), later))


def selfcheck() -> None:
    turns = {q: {"conv": q[0]} for q in ("a1", "a2", "b1")}
    c = compare({"a1": 1.0, "a2": 1.0, "b1": 0.0}, dict.fromkeys(turns, 0.0), turns)
    assert c["ci"] == [0.0, 1.0] and c["better"] == 2, c  # whole conversations are resampled


if __name__ == "__main__":
    selfcheck()
    raise SystemExit(main())
