"""Build benchmarks/results/readme_summary.json (the README charts' data) from phase-2 runs.

    python benchmarks/readme_summary.py RUNS_DIR     # reads RUNS_DIR/p2-*.jsonl and their .perq.jsonl

The runs are ``clean_bench.py --phase 2 --conv --results RUNS_DIR/p2-<name>.jsonl`` files. Every
clean arm must carry the fingerprint of the cleaner in this checkout, so the summary describes the
code it ships with.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import paired_ci
from clean_bench import cleaner_fingerprint

OUT = Path(__file__).resolve().parent / "results" / "readme_summary.json"
DATASETS = ("scifact", "nfcorpus", "fiqa", "miracl-th")
LEVELS = ("light", "medium", "heavy")


def load(runs: Path) -> tuple[dict, set]:
    """(dataset, model, arm, level) -> {qid: nDCG@10}, and the cleaner fingerprints seen."""
    perq = {}
    for f in runs.glob("p2-*.perq.jsonl"):
        for line in f.open(encoding="utf-8"):
            d = json.loads(line)
            perq[d["pq"]] = d["ndcg@10"]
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
            rows[(d["dataset"], d["model"].split("/")[-1], d["arm"], d.get("level"))] = perq[d["pq"]]
    return rows, prints


def main() -> None:
    runs = Path(sys.argv[1])
    rows, prints = load(runs)
    if prints != {cleaner_fingerprint()}:
        sys.exit(f"runs used cleaner {sorted(prints)}, this checkout is {cleaner_fingerprint()}")
    mean = lambda d: round(sum(d.values()) / len(d), 5)  # noqa: E731
    ci = lambda a, b: [round(x, 5) for x in paired_ci(a, b)]  # noqa: E731
    out = {"_about": "nDCG@10 means per (retriever, dataset, arm) from benchmarks/clean_bench.py phase 2 "
                     f"(cleaner fingerprint {cleaner_fingerprint()}), built by benchmarks/readme_summary.py. "
                     "ci = [mean, low, high] paired-bootstrap 95% CI of the per-query difference "
                     "(1000 resamples, seed 0).",
           "retrievers": {}, "history": {}}
    models = sorted({k[1] for k in rows if k[0] != "topiocqa"})
    for m in models:
        r = out["retrievers"][m] = {}
        for ds in DATASETS:
            g = lambda arm, lv=None: rows.get((ds, m, arm, lv))  # noqa: B023, E731
            if g("raw") is None:
                continue
            cell = r[ds] = {"raw": mean(g("raw")), "clean_raw": mean(g("clean_raw")),
                            "clean_raw_minus_raw_ci": ci(g("clean_raw"), g("raw")), "n_queries": len(g("raw"))}
            for lv in LEVELS:
                cell[lv] = {"noisy": mean(g("noisy", lv)), "clean_noisy": mean(g("clean_noisy", lv)),
                            "clean_minus_noisy_ci": ci(g("clean_noisy", lv), g("noisy", lv))}
        a, b = rows.get(("topiocqa", m, "clean_hist", None)), rows.get(("topiocqa", m, "clean_nohist", None))
        if a and b:
            out["history"][m] = {"without": mean(b), "with": mean(a), "ci": ci(a, b), "n_turns": len(a)}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
