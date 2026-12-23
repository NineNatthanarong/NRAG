"""What the 15-character Thai history rule costs when the short message stands on its own
(docs/short-thai-history-plan.md).

    python benchmarks/short_thai_bench.py --data-dir datasets --list    # messages only, no scores
    python benchmarks/short_thai_bench.py --data-dir datasets --out FILE.json

Scores the nrag of this checkout. The published harm is of the rule up to fd5eb38: run commit
f4a7a6a for it. Needs the MIRACL-th files and mqa-th/data.th.cqa.json.gz in --data-dir. No model, no network.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ir_metrics import per_query  # noqa: E402
from lexical import LexicalIndex  # noqa: E402

from nrag import rules, to_query  # noqa: E402
from nrag.cleaner import Cleaner  # noqa: E402
from nrag.retrieve import Index  # noqa: E402

LABELS = Path(__file__).resolve().parent / "data" / "short_thai_labels.tsv"
SEEDS = range(5)
METRICS = ("ndcg@10", "recall@10", "hit@5")
HEALTH = {"honestdocs.co", "hd.co.th"}
LOADERS = {"health": "load_health", "miracl": "load_miracl"}
KINDS = ("bm25", "tfidf", "index")
WORKERS = 4


def fires_on_length(message: str) -> bool:
    """Up to 15 Thai characters, no opener and no reference word: the messages that got history
    only for being short up to commit fd5eb38, whatever the rule is now."""
    out = rules.strip_filler(rules.strip_markup(rules.normalize(message)))
    opened = rules.opens_topic(rules.strip_markup(rules.normalize(message)))
    bare = rules._without_bare_filler(out, opened)
    if not rules._THAI_CHAR.search(out) or opened or len(rules._SPACES.sub("", bare)) > 15:
        return False
    return not (
        rules._TH_REF.search(bare) or rules._TH_FOLLOW.search(bare) or rules._ack_then_follow(bare)
    )


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def load_health(root: Path):
    """Every ask-a-doctor post (title + text) and answer; posts with the same text are one."""
    docs, posts = [], {}
    with gzip.open(root / "mqa-th/data.th.cqa.json.gz", "rt", encoding="utf-8") as fh:
        for page in map(json.loads, fh):
            if page.get("domain") not in HEALTH:
                continue
            for q in page["questions"]:
                title, body = (plain(re.sub("=+", " ", q.get(k) or "")) for k in ("name", "text"))
                post = (body if title[:30] == body[:30] else f"{title} {body}".strip())[:600]
                answers = [a for a in (plain(x["text"] or "") for x in q["answers"]) if len(a) >= 40]
                if answers and re.search("[ก-ฮ]", post):
                    posts.setdefault(post, []).extend(range(len(docs), len(docs) + len(answers)))
                    docs += answers
    corpus = {f"{i:06d}": ("", d) for i, d in enumerate(docs)}
    return corpus, list(posts), {p: {f"{i:06d}": 1 for i in r} for p, r in posts.items()}


def load_miracl(root: Path, n_distractors: int = 50_000):
    """MIRACL-th train + dev topics; judged passages of the short ones + sampled distractors."""
    base, rel, judged, posts = root / "miracl__miracl/miracl-v1.0-th", {}, set(), []
    for split in ("train", "dev"):
        topics = dict(
            line.rstrip("\n").split("\t", 1)
            for line in open(base / f"topics/topics.miracl-v1.0-th-{split}.tsv", encoding="utf-8")
        )
        posts += topics.values()
        for line in open(base / f"qrels/qrels.miracl-v1.0-th-{split}.tsv", encoding="utf-8"):
            q, _, d, s = line.split()
            if fires_on_length(topics[q]):
                judged.add(d)
                if int(s) > 0:
                    rel.setdefault(topics[q], {})[d] = int(s)
    kept, rest = {}, []
    for part in ("docs-0", "docs-1"):
        path = root / f"miracl__miracl-corpus/miracl-corpus-v1.0-th/{part}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for d in map(json.loads, fh):
                item = (str(d["docid"]), (d.get("title", ""), d.get("text", "")))
                if item[0] in judged:
                    kept[item[0]] = item[1]
                else:
                    rest.append(item)
    kept.update(random.Random(0).sample(rest, n_distractors))
    return kept, list(dict.fromkeys(posts)), rel


def labels() -> dict[str, str]:
    """One "context" message is left out of the file: it is only a person's name."""
    rows = [line.split("\t") for line in LABELS.read_text(encoding="utf-8").splitlines()[1:]]
    return {message: label for label, message in rows}


def histories(message: str, posts: list[str], near: list[str]) -> dict[str, list[list[str]]]:
    """Condition -> one history (oldest first) per seed. Only posts that say something count."""
    own = to_query(message)

    def content(h: str) -> bool:  # it says something, and something else than the message
        return Cleaner()._content(h) not in ("", own)

    def draw(seed: int, n: int) -> list[str]:
        rng, out = random.Random(f"{seed}:{message}"), []
        while len(out) < n:
            h = rng.choice(posts)
            if h != message and h not in out and content(h):
                out.append(h)
        return out

    two = [draw(s, 2) for s in SEEDS]
    return {
        "random1": [t[-1:] for t in two],  # the same previous turn as random2
        "random2": two,
        "near1": [[h] for h in near if h != message and content(h)][:1],
    }


def boot(values: np.ndarray) -> list[float]:
    idx = np.random.default_rng(0).integers(0, len(values), (10_000, len(values)))
    return [round(float(x), 4) for x in np.percentile(values[idx].mean(1), [2.5, 97.5])]


def summary(rows: list[dict], cond: str, metric: str) -> dict:
    base = np.array([r["none"][metric] for r in rows])
    d = np.array([np.mean(r[cond][metric]) for r in rows]) - base
    return {"n": len(rows), "none": round(float(base.mean()), 4), "diff": round(float(d.mean()), 4),
            "ci": boot(d), "better": int((d >= 0.1).sum()), "worse": int((d <= -0.1).sum())}


def search_all(search, queries: list[str]) -> dict[str, dict[str, float]]:
    """Each distinct query once, in forked workers that share the built index."""
    global _search
    _search = search
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        return dict(zip(queries, pool.map(_call, queries, chunksize=8), strict=True))


def _call(query: str) -> dict[str, float]:
    return _search(query)


def run(root: Path, sets: list[str], kinds: list[str]) -> dict:
    result: dict = {}
    label_of = labels()
    for name in sets:
        corpus, posts, rel = globals()[LOADERS[name]](root)
        short = [p for p in posts if p in rel and fires_on_length(p)]
        rate = sum(map(fires_on_length, posts)) / len(posts)
        ids = list(corpus)
        texts = [" ".join(corpus[d]).strip() for d in ids]
        by_post = LexicalIndex("bm25", posts)
        hist = {m: histories(m, posts, [posts[i] for i, _ in by_post.search(m, 20)]) for m in short}
        print(f"{name}: {len(posts)} messages, {rate:.2%} fire on length alone; "
              f"{len(short)} scored, {len(ids)} documents", flush=True)
        asked = {m: {c: [to_query(m, history=h) for h in hs] for c, hs in hist[m].items()}
                 for m in short}
        distinct = list(dict.fromkeys(
            [to_query(m) for m in short] + [q for a in asked.values() for qs in a.values() for q in qs]
        ))
        for kind in kinds:
            if kind == "index":
                index = Index()
                index.add([corpus[d][1] for d in ids], ids, titles=[corpus[d][0] for d in ids])
                found = search_all(lambda q, ix=index: dict(ix.search(q, k=10)), distinct)
            else:
                lex = LexicalIndex(kind, texts)
                found = search_all(lambda q, ix=lex: {ids[i]: s for i, s in ix.search(q, 10)}, distinct)

            def score(q, m, found=found):
                got = {"q": found[q]}
                return {k: per_query({"q": rel[m]}, got, k)["q"] for k in METRICS}

            rows = []
            for m in short:
                row = {"message": m, "label": label_of.get(m, "context") if name == "health" else "alone",
                       "none": score(to_query(m), m), "queries": {}}
                for cond, qs in asked[m].items():
                    s = [score(q, m) for q in qs]
                    row[cond] = {k: [x[k] for x in s] for k in METRICS}
                    row["queries"][cond] = qs
                rows.append(row)
            result[f"{name}|{kind}"] = rows
            for group, keep in (("alone", {"alone"}), ("needs context", {"context"})):
                sub = [r for r in rows if r["label"] in keep]
                for cond in hist[short[0]] if sub else ():
                    have = [r for r in sub if r[cond]["ndcg@10"]]
                    print(f"  {kind:5} {group:13} {cond:7}", summary(have, cond, "ndcg@10"),
                          "hit@5", summary(have, cond, "hit@5")["none"],
                          summary(have, cond, "hit@5")["diff"], flush=True)
    return result


def selfcheck() -> None:
    assert fires_on_length("บัตรหายทำไง") and not fires_on_length("แล้วราคาล่ะ")
    assert not fires_on_length("สวัสดีค่ะ บัตรหายทำไง") and not fires_on_length("refund policy?")
    rows = [{"none": {"x": 1.0}, "c": {"x": [0.0, 0.5]}}, {"none": {"x": 0.0}, "c": {"x": [0.0, 0.0]}}]
    s = summary(rows, "c", "x")
    assert s["diff"] == -0.375 and s["worse"] == 1 and s["better"] == 0, s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--list", action="store_true", help="print the short health messages and stop")
    ap.add_argument("--sets", nargs="+", choices=LOADERS, default=list(LOADERS))
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.list:
        _, posts, rel = load_health(args.data_dir)
        print("\n".join(p for p in posts if fires_on_length(p)))
        return 0
    result = run(args.data_dir, args.sets, args.kinds)
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    selfcheck()
    raise SystemExit(main())
