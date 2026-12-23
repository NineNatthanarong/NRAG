"""The compact NRAG method: the code blocks of ADAPT.md, run as they are printed there.

    python benchmarks/variant_bench.py --variant compact:to_query --level heavy   # chat noise
    python benchmarks/compact.py                                    # follow-ups (TopiOCQA dev)

Both rank with bm25 and tfidf: local, free, no key. The second needs numpy and datasets/.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def blocks(guide: Path = ROOT / "ADAPT.md") -> list[str]:
    """The guide's Python blocks, in order; the last one uses the functions of the others."""
    return re.findall(r"```python\n(.*?)```", guide.read_text(encoding="utf-8"), re.S)


_names: dict = {}
for _block in blocks():
    exec(_block, _names)
to_query = _names["to_query"]


def main(data_dir: str) -> None:
    sys.path.insert(0, str(ROOT))
    from bench_common import load_topiocqa, paired_ci
    from clean_bench import doc_text, lexical_run
    from ir_metrics import per_query
    from lexical import LEXICAL, LexicalIndex

    import nrag

    corpus, turns, qrels = load_topiocqa(data_dir)
    ids, qids = list(corpus), list(turns)
    arms = {
        "message alone": [turns[q][0] for q in qids],
        "compact": [to_query(*turns[q]) for q in qids],
        "nrag": [nrag.to_query(turns[q][0], history=turns[q][1]) for q in qids],
    }
    for model in LEXICAL:
        index = LexicalIndex(model, [doc_text(corpus[d]) for d in ids])
        scores = {a: per_query(qrels, lexical_run(index, t, ids, qids)) for a, t in arms.items()}
        for arm, s in scores.items():
            print(f"{model} {arm:<14} nDCG@10 {sum(s.values()) / len(s):.4f}")
        for other in ("message alone", "nrag"):
            d, lo, hi = paired_ci(scores["compact"], scores[other])
            print(f"{model} compact - {other}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "datasets"))
