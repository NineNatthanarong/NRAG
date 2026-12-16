"""Go/no-go gates for the query-cleaning benchmark.

A cell is one dataset x one embedder: {"dataset", "embedder", "lang", "raw", "noisy",
optionally "clean_noisy", "clean_raw"}, values are nDCG@10. Cells are judged one by one,
never averaged.
"""

from __future__ import annotations

MIN_GAP = 0.01        # raw - noisy below this is run-to-run noise
MIN_RECOVERY = 0.5    # to_query(noisy) must win back at least half the gap
MAX_HARM = 0.002      # to_query(raw) may cost at most this much
EPS = 1e-9            # float slack so a boundary value counts as on the boundary

ARMS_BY_LEVEL = ("noisy", "clean_noisy")   # depend on the noise level
ARMS_FLAT = ("raw", "clean_raw")           # stored with level=None
CLEAN_ARMS = ("clean_noisy", "clean_raw", "clean_nohist", "clean_hist")


def _gap(c: dict) -> float:
    return c["raw"] - c["noisy"]


def _name(c: dict) -> str:
    return f"{c['dataset']}/{c['embedder']}"


def phase0_verdict(cells: list[dict]) -> str:
    """"pivot" (noise barely hurts anywhere), "thai_only", or "continue"."""
    hurt = [c for c in cells if _gap(c) >= MIN_GAP - EPS]
    if not hurt:
        return "pivot"
    if all(c["lang"] == "th" for c in hurt):
        return "thai_only"
    return "continue"


def phase2_verdict(cells: list[dict]) -> tuple[str, list[str]]:
    """("ship", []) or ("fail", reasons): recovery >= 50% where gap >= 0.01, no harm anywhere."""
    reasons: list[str] = []
    for c in cells:
        gap = _gap(c)
        if gap >= MIN_GAP - EPS:
            rec = (c["clean_noisy"] - c["noisy"]) / gap
            if rec < MIN_RECOVERY - EPS:
                reasons.append(f"{_name(c)}: to_query(noisy) recovers {rec:.0%} of a {gap:.4f} gap "
                               f"(needs {MIN_RECOVERY:.0%})")
        if c["clean_raw"] < c["raw"] - MAX_HARM - EPS:
            reasons.append(f"{_name(c)}: to_query(raw) {c['clean_raw']:.4f} < raw {c['raw']:.4f} "
                           f"- {MAX_HARM}")
    return ("fail", reasons) if reasons else ("ship", [])


def conv_verdict(with_hist: dict[str, float], without_hist: dict[str, float]) -> bool:
    """History carry-over pays off: +0.01 nDCG@10 or more on every embedder."""
    return bool(with_hist) and all(
        with_hist[e] >= without_hist[e] + MIN_GAP - EPS for e in without_hist)


def latest_cleaner(rows: list[dict]) -> str | None:
    """Fingerprint of the cleaner behind the newest clean-arm row (None if there is none)."""
    return next((r.get("cleaner") for r in reversed(rows) if r["arm"] in CLEAN_ARMS), None)


def latest_setup(rows: list[dict]) -> list[dict]:
    """The rows of each (dataset, embedder)'s newest setup (``row["setup"]``: the corpus as
    indexed, the query set, the model, its prefixes, a lexical retriever's code and
    parameters), so a re-run after a config edit never pairs with rows of the old config."""
    newest = {(r["dataset"], r["embedder"]): r.get("setup") for r in rows}
    return [r for r in rows if r.get("setup") == newest[r["dataset"], r["embedder"]]]


def build_cells(rows: list[dict], level: str) -> list[dict]:
    """Latest nDCG@10 per (dataset, embedder, arm) at ``level`` -> gate cells.

    Only rows of the cell's newest setup count (``latest_setup``). Clean arms count only
    when the newest cleaner produced them (``row["cleaner"]``), so a verdict never mixes
    scores from two versions of the rules. to_query(noisy) counts only when it cleaned the
    very noise of the cell's latest noisy row (``row["noiser"]``, a sha of the noisy
    queries), so a re-run after a noiser edit never pairs new noise with old cleaning.
    """
    rows = latest_setup(rows)
    newest = latest_cleaner(rows)
    noise_of = {(r["dataset"], r["embedder"]): r.get("noiser") for r in rows
                if r["arm"] == "noisy" and r.get("level") == level}
    acc: dict[tuple[str, str], dict] = {}
    for r in rows:
        arm = r["arm"]
        if arm in CLEAN_ARMS and r.get("cleaner") != newest:
            continue
        if arm == "clean_noisy" and r.get("noiser") != noise_of.get((r["dataset"], r["embedder"])):
            continue
        if arm in ARMS_BY_LEVEL and r.get("level") != level:
            continue
        if arm in ARMS_FLAT and r.get("level") not in (None, level):
            continue
        if arm not in ARMS_BY_LEVEL + ARMS_FLAT:
            continue
        c = acc.setdefault((r["dataset"], r["embedder"]),
                           {"dataset": r["dataset"], "embedder": r["embedder"], "lang": r["lang"]})
        c[arm] = r["metrics"]["ndcg@10"]
        if r.get("pq"):  # the row's per-query scores (clean_bench sidecar), for paired CIs
            c.setdefault("pq", {})[arm] = r["pq"]
        elif "pq" in c:  # a newer row without them: never pair an older row's scores
            c["pq"].pop(arm, None)
    return [c for c in acc.values() if "raw" in c and "noisy" in c]


def verdict_lines(cells: list[dict], expected: set[tuple[str, str]]) -> list[str]:
    """Markdown verdict lines. Says "incomplete" instead of judging while an expected
    (dataset, embedder) cell, or in Phase 2 a cell's clean arms, is missing. Only expected
    cells are judged: other embedders' rows are reported elsewhere, never judged."""
    cells = [c for c in cells if (c["dataset"], c["embedder"]) in expected]
    have = {(c["dataset"], c["embedder"]) for c in cells}
    gone = sorted(f"{d}/{e}" for d, e in expected - have)
    if gone:
        return [f"**Verdict:** incomplete, missing {', '.join(gone)}"]
    lines = [f"**Phase 0 verdict:** `{phase0_verdict(cells)}`"]
    if any("clean_noisy" in c or "clean_raw" in c for c in cells):
        bare = sorted(_name(c) for c in cells if not ("clean_noisy" in c and "clean_raw" in c))
        if bare:
            lines.append("**Phase 2 verdict:** incomplete, no clean arms from the newest cleaner "
                         f"on the latest noise for {', '.join(bare)}")
        else:
            verdict, reasons = phase2_verdict(cells)
            lines.append(f"**Phase 2 verdict:** `{verdict}`")
            lines += [f"- {r}" for r in reasons]
    return lines
