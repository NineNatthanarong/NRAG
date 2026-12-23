"""Build benchmarks/results/readme_summary.json (the README charts' data) from phase-2 runs.

    python benchmarks/readme_summary.py RUNS_DIR     # reads RUNS_DIR/p2-*.jsonl and their .perq.jsonl

The runs are ``clean_bench.py --phase 2 --conv --results RUNS_DIR/p2-<name>.jsonl`` files. Every
clean arm must carry the fingerprint of the cleaner in this checkout, so the summary describes the
code it ships with.

``vs_*`` blocks say who is helped and who is hurt, per query: the share of messages the arm changed,
the queries that gained or lost a relevant document in the top 3, those whose nDCG@10 fell by 0.1 or
more, those whose relevant document fell from rank 1 out of the top 10, and the 20 that lost most. A
clean query is ``safe`` when the CI's lower end is above -0.002, a margin fixed before this run. ``history`` resamples whole conversations; ``followups`` is every turn
after a conversation's first, which has no history to add.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import conv_ci, paired_ci
from clean_bench import cleaner_fingerprint

OUT = Path(__file__).resolve().parent / "results" / "readme_summary.json"
DATASETS = ("scifact", "nfcorpus", "fiqa", "miracl-th", "th-forum", "th-health")
LEVELS = ("light", "medium", "heavy")
MARGIN = 0.002  # nDCG@10 a clean query may lose
BIG = 0.1  # a large drop of one query's nDCG@10


def load(runs: Path) -> tuple[dict, set]:
    """(dataset, model, arm, level) -> its row's scores, and the cleaner fingerprints seen.
    Scores: {"ndcg@10": {qid: x}, "hit@3" and "hit@1": the same, "changed": share of queries}."""
    perq = {}
    for f in runs.glob("p2-*.perq.jsonl"):
        for line in f.open(encoding="utf-8"):
            d = json.loads(line)
            perq[d["pq"]] = d
    rows, prints = {}, set()
    for f in runs.glob("p2-*.jsonl"):
        if f.name.endswith(".perq.jsonl"):
            continue
        for line in f.open(encoding="utf-8"):
            d = json.loads(line)
            if d.get("pq") not in perq or d.get("limited") or d.get("doc_noise", "none") != "none":
                continue
            if "cleaner" in d:
                prints.add(d["cleaner"])
            key = (d["dataset"], d["model"].split("/")[-1], d["arm"], d.get("level"))
            rows[key] = perq[d["pq"]] | {"changed": d["changed"]}
    return rows, prints


def harm(a: dict, b: dict, keep=lambda q: True) -> dict:
    """Queries helped and hurt by arm ``a`` against ``b``, and the 20 that lost most."""
    qs = sorted(q for q in a["ndcg@10"] if keep(q))
    d = {q: a["ndcg@10"][q] - b["ndcg@10"][q] for q in qs}
    hit = [a["hit@3"][q] - b["hit@3"][q] for q in qs]
    worst = sorted(qs, key=lambda q: (d[q], q))[:20]
    return {"hit3_gained": sum(h > 0 for h in hit), "hit3_lost": sum(h < 0 for h in hit),
            "big_drops": sum(x <= -BIG for x in d.values()),
            "first_to_none": sum(b["hit@1"][q] > 0 and a["ndcg@10"][q] == 0 for q in qs), "n": len(qs),
            "worst": {q: round(d[q], 3) for q in worst if d[q] < 0}}


def main() -> None:
    runs = Path(sys.argv[1])
    rows, prints = load(runs)
    if prints != {cleaner_fingerprint()}:
        sys.exit(f"runs used cleaner {sorted(prints)}, this checkout is {cleaner_fingerprint()}")

    def mean(d: dict) -> float:
        return round(sum(d.values()) / len(d), 5)

    def ci(a: dict, b: dict, boot=paired_ci) -> list[float]:
        return [round(x, 5) for x in boot(a, b)]

    out = {"_about": "nDCG@10 means per (retriever, dataset, arm) from benchmarks/clean_bench.py phase 2 "
                     f"(cleaner fingerprint {cleaner_fingerprint()}), built by benchmarks/readme_summary.py. "
                     "ci = [mean, low, high] paired-bootstrap 95% CI of the per-query difference "
                     "(1000 resamples, seed 0); history resamples whole conversations.",
           "retrievers": {}, "history": {}}
    for m in sorted({k[1] for k in rows if k[0] != "topiocqa"}):
        r = out["retrievers"][m] = {}
        for ds in DATASETS:
            raw, clean = rows.get((ds, m, "raw", None)), rows.get((ds, m, "clean_raw", None))
            if raw is None:
                continue
            diff = ci(clean["ndcg@10"], raw["ndcg@10"])
            cell = r[ds] = {"raw": mean(raw["ndcg@10"]), "clean_raw": mean(clean["ndcg@10"]),
                            "clean_raw_minus_raw_ci": diff, "safe": diff[1] > -MARGIN,
                            "n_queries": len(raw["ndcg@10"]),
                            "vs_raw": {"changed": round(clean["changed"], 4)} | harm(clean, raw)}
            for lv in LEVELS:
                noisy, fixed = rows.get((ds, m, "noisy", lv)), rows.get((ds, m, "clean_noisy", lv))
                if noisy:
                    cell[lv] = {"noisy": mean(noisy["ndcg@10"]), "clean_noisy": mean(fixed["ndcg@10"]),
                                "clean_minus_noisy_ci": ci(fixed["ndcg@10"], noisy["ndcg@10"]),
                                "vs_noisy": {"changed": round(fixed["changed"], 4)} | harm(fixed, noisy)}
        a, b = (rows.get(("topiocqa", m, arm, None)) for arm in ("clean_hist", "clean_nohist"))
        if a and b:
            h = out["history"][m] = {}
            for part, keep in (("all", lambda q: True), ("followups", lambda q: not q.endswith("_1"))):
                pa, pb = ({q: v for q, v in x["ndcg@10"].items() if keep(q)} for x in (a, b))
                h[part] = {"without": mean(pb), "with": mean(pa), "ci": ci(pa, pb, conv_ci),
                           "n_turns": len(pa), "vs_without": harm(a, b, keep)}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
