"""Does to_query() keep what matters and drop the filler? An offline check: no embedder, no network.

Reads JSON Lines written by annotators who never saw the cleaner's rules (benchmarks/heldout/).
Each line: {"id", "lang", "message", "history", "core", "must_keep", "must_drop", "trap"}.
Per file it reports, for to_query(message) without history:
  keep  share of must_keep strings that survive (anything under 100% is a harm: listed below)
  drop  share of must_drop strings that are gone (recall of the filler rules)
  core  share of messages whose output equals the annotated core query, ignoring case and
        final punctuation
shortcut: a must_drop string counts as removed only if it no longer appears anywhere in the
output, so a filler word that also occurs as content is scored as missed.

Usage:
    python benchmarks/heldout_check.py [DIR] [--show N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from nrag import to_query  # noqa: E402
from nrag.rules import normalize  # noqa: E402


def _present(s: str, out: str) -> bool:
    # Compared after rule 1 (both sides fold Thai digits) and without inline-code backticks,
    # which the spec removes; emoji and words still count.
    canon = normalize(s).replace("`", "")
    return s in out or (canon != "" and canon in out)


def _loose(s: str) -> str:
    return normalize(s).casefold().rstrip(" ?!.")


def score(rows: list[dict]) -> dict:
    keep = kept = drop = dropped = core = 0
    lost, missed = [], []
    for r in rows:
        out = to_query(r["message"])
        for s in r["must_keep"]:
            keep += 1
            if _present(s, out):
                kept += 1
            else:
                lost.append((r["id"], s, r["message"], out))
        for s in r["must_drop"]:
            drop += 1
            if _present(s, out):
                missed.append((r["id"], s, r["message"], out))
            else:
                dropped += 1
        core += _loose(out) == _loose(r["core"])
    return {"n": len(rows), "keep": kept / keep if keep else 1.0, "keep_total": keep,
            "drop": dropped / drop if drop else 1.0, "drop_total": drop,
            "core": core / len(rows) if rows else 0.0, "lost": lost, "missed": missed}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir", nargs="?", default=str(HERE / "heldout"))
    ap.add_argument("--show", type=int, default=10, help="examples to list per file")
    args = ap.parse_args()
    files = sorted(Path(args.dir).glob("*.jsonl"))
    if not files:
        print(f"no .jsonl files in {args.dir}", file=sys.stderr)
        return 2
    print(f"{'file':<28}{'n':>5}{'keep':>9}{'drop':>9}{'core':>8}")
    worst = 1.0
    for f in files:
        rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        s = score(rows)
        worst = min(worst, s["keep"])
        print(f"{f.stem:<28}{s['n']:>5}{s['keep']:>8.1%} {s['drop']:>8.1%}{s['core']:>8.1%}")
        for rid, sub, msg, out in s["lost"][: args.show]:
            print(f"   LOST {sub!r} in {rid}: {msg!r} -> {out!r}")
        for rid, sub, msg, out in s["missed"][: args.show]:
            print(f"   kept filler {sub!r} in {rid}: {msg!r} -> {out!r}")
    return 0 if worst == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
