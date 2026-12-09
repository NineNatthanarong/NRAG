"""Go/no-go gates for the query-cleaning benchmark (spec §7).

A cell is one dataset x one embedder: {"dataset", "embedder", "lang", "raw", "noisy",
optionally "clean_noisy", "clean_raw"}, values are nDCG@10. Cells are judged one by one,
never averaged.
"""

from __future__ import annotations

MIN_GAP = 0.01        # raw - noisy below this is run-to-run noise
MIN_RECOVERY = 0.5    # clean(noisy) must win back at least half the gap
MAX_HARM = 0.002      # clean(raw) may cost at most this much
EPS = 1e-9            # float slack so a boundary value counts as on the boundary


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
                reasons.append(f"{_name(c)}: clean(noisy) recovers {rec:.0%} of a {gap:.4f} gap "
                               f"(needs {MIN_RECOVERY:.0%})")
        if c["clean_raw"] < c["raw"] - MAX_HARM - EPS:
            reasons.append(f"{_name(c)}: clean(raw) {c['clean_raw']:.4f} < raw {c['raw']:.4f} "
                           f"- {MAX_HARM}")
    return ("fail", reasons) if reasons else ("ship", [])


def conv_verdict(with_hist: dict[str, float], without_hist: dict[str, float]) -> bool:
    """History carry-over pays off: +0.01 nDCG@10 or more on every embedder."""
    return bool(with_hist) and all(
        with_hist[e] >= without_hist[e] + MIN_GAP - EPS for e in without_hist)
