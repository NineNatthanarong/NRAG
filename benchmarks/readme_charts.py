"""Draw the README charts from benchmarks/results/readme_summary.json (stdlib only).

    python benchmarks/readme_charts.py           # writes assets/bench-noise.svg, assets/bench-history.svg
    python benchmarks/readme_charts.py --png     # also renders 2x PNGs (macOS: qlmanage + sips)

The README embeds the PNGs, because PyPI does not render SVG images.
"""

# ruff: noqa: RUF001  (en dashes and the minus sign are the charts' typography)
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "benchmarks" / "results" / "readme_summary.json"
ASSETS = ROOT / "assets"

# one accent hue (with NRAG) against a gray ring (without); text stays in the two inks
INK, INK2, GRID, AXIS = "#191919", "#666666", "#ebebeb", "#b8b8b8"
BEFORE, AFTER, LINK = "#8a8a8a", "#257de0", "#b6d5f8"
FONT = 'system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif'
W, PAD = 960, 40
EN = ("scifact", "nfcorpus", "fiqa")  # every retriever ran these three; Thai is in the README tables

NAMES = {  # the charts order rows by heavy-noise gain (noise_rows)
    "bm25": ("BM25", "lexical"),
    "tfidf": ("TF-IDF", "lexical"),
    "all-minilm-l6-v2": ("all-MiniLM-L6-v2", "small, English"),
    "bge-base-en-v1.5": ("bge-base-en-v1.5", "base, English"),
    "text-embedding-3-small": ("text-embedding-3-small", "OpenAI API"),
    "multilingual-e5-large": ("multilingual-e5-large", "large, multilingual"),
    "bge-m3": ("bge-m3", "large, multilingual"),
    "qwen3-embedding-4b": ("Qwen3-Embedding-4B", "LLM-based, 4B"),
}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=13, fill=INK, weight=400, anchor="start", num=False):
    style = ' style="font-variant-numeric:tabular-nums"' if num else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{style}>{esc(s)}</text>')


def ring(x, y):  # "without": hollow, so shape and position carry it, not color alone
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#ffffff" stroke="{BEFORE}" stroke-width="2"/>'


def dot(x, y):  # "with": filled, with a 2px surface ring where it meets the connector
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7.5" fill="#ffffff"/><circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{AFTER}"/>'


def dumbbell(x_a, x_b, y):
    return [f'<line x1="{x_a:.1f}" y1="{y}" x2="{x_b:.1f}" y2="{y}" stroke="{LINK}" stroke-width="2.5"/>',
            ring(x_a, y), dot(x_b, y)]


def card(h: int, body: list[str], label: str) -> str:
    # square, no border: seamless on white pages, a plain panel on dark ones
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" '
            f'role="img" aria-label="{esc(label)}" font-family=\'{FONT}\'>\n'
            f'<rect width="{W}" height="{h}" fill="#ffffff"/>\n' + "\n".join(body) + "\n</svg>\n")


def legend(y, before: str, after: str) -> list[str]:
    x = PAD + 6 + 8 + 7.4 * len(before) + 22
    return [ring(PAD + 6, y - 5), text(PAD + 18, y, before, 14, INK2),
            f'<line x1="{x:.1f}" y1="{y - 5}" x2="{x + 24:.1f}" y2="{y - 5}" stroke="{LINK}" stroke-width="2.5"/>',
            dot(x + 32, y - 5), text(x + 46, y, after, 14, INK2)]


def noise_rows(data: dict) -> list[tuple]:
    """(key, name, kind, {level: (noisy %, clean %, gain %)}) over EN, sorted by heavy gain.
    Pooled: mean nDCG@10 over the datasets, then the ratio (fiqa's low scores weigh less)."""
    rows = []
    for key, (name, kind) in NAMES.items():
        r = data["retrievers"][key]
        raw = sum(r[d]["raw"] for d in EN)
        agg = {}
        for lv in ("medium", "heavy"):
            noisy = sum(r[d][lv]["noisy"] for d in EN)
            clean = sum(r[d][lv]["clean_noisy"] for d in EN)
            agg[lv] = (100 * noisy / raw, 100 * clean / raw, 100 * (clean / noisy - 1))
        rows.append((key, name, kind, agg))
    return sorted(rows, key=lambda t: -t[3]["heavy"][2])


def noise_chart(data: dict) -> str:
    rows = noise_rows(data)
    heavy = [a["heavy"] for *_, a in rows]
    back = [(c - n) / (100 - n) * 100 for n, c, _ in heavy]
    lost = [100 - n for n, _, _ in heavy]
    label_w, x1, col_h, col_m = 232, 720, 820, 912
    x0, lo, hi = PAD + label_w, 60.0, 100.0
    sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    top, row_h = 206, 42
    y_end = top + row_h * (len(rows) - 1) + 20
    h = y_end + 150
    ex = rows[0]
    body = [
        text(PAD, 50, f"to_query() wins back {min(back):.0f}–{max(back):.0f}% of what heavy chat noise costs", 23, INK, 650),
        text(PAD, 80, "Mean nDCG@10 over scifact, nfcorpus and fiqa, as a % of the same retriever's score on the "
                      "original query.", 15, INK2),
        text(PAD, 101, f"Heavy noise costs {min(lost):.0f}–{max(lost):.0f}%. Each row is scaled to its own "
                       "retriever, so the rows are not a ranking.", 15, INK2),
        *legend(140, "noisy message", "after to_query()"),
        text((col_h + col_m) / 2 - 22, top - 44, "gain vs noisy", 13, INK, 600, "middle"),
        text(col_h, top - 22, "heavy", 13, INK2, 400, "end"),
        text(col_m, top - 22, "medium", 13, INK2, 400, "end"),
        text(x1 + 3, top - 22, "original query", 13, INK2, 400, "end"),
    ]
    for t in (60, 70, 80, 90, 100):
        body.append(f'<line x1="{sx(t):.1f}" y1="{top - 14}" x2="{sx(t):.1f}" y2="{y_end}" '
                    f'stroke="{AXIS if t == 100 else GRID}" stroke-width="1"/>')
        body.append(text(sx(t), y_end + 20, f"{t}%", 13, INK2, 400, "middle", True))
    body.append(text((x0 + x1) / 2, y_end + 42, "heavy noise: nDCG@10 as % of the original query's score",
                     13, INK2, 400, "middle"))
    for j, (_, name, kind, agg) in enumerate(rows):
        y = top + row_h * j
        noisy, clean, gain = agg["heavy"]
        body += dumbbell(sx(noisy), sx(clean), y)
        body.append(text(col_h, y + 5, f"+{gain:.0f}%", 16, INK, 650, "end", True))
        body.append(text(col_m, y + 5, f"+{agg['medium'][2]:.0f}%", 15, INK2, 400, "end", True))
        body.append(text(PAD, y + 1, name, 15, INK, 550))
        body.append(text(PAD, y + 18, kind, 13, INK2))
    n, c, g = ex[3]["heavy"]
    foot = y_end + 80
    body += [
        text(PAD, foot, f"Gain = nDCG@10 after to_query() ÷ nDCG@10 of the noisy message − 1. {ex[1]}, heavy: "
                        f"{n:.0f}% → {c:.0f}% of the original = +{g:.0f}%.", 13, INK2),
        text(PAD, foot + 20, "The noise is synthetic: our generator adds greetings, thanks, polite particles, emoji "
                             "and stretched letters to real queries.", 13, INK2),
        text(PAD, foot + 40, "Every heavy-noise gain is significant on every dataset (paired-bootstrap 95% CI). "
                             "Light noise costs under 2%. Thai: see the tables.", 13, INK2),
    ]
    return card(h, body, "Dumbbell chart: mean nDCG@10 of heavily noised chat queries and of to_query() output, as a "
                         "share of the original query's score, for 8 retrievers, with heavy and medium gains.")


def history_chart(data: dict) -> str:
    hist = data["history"]
    order = [k for k, *_ in noise_rows(data)]
    rows = [(NAMES[k][0], NAMES[k][1], hist[k]["followups"]) for k in order]
    pct = [100 * (v["with"] / v["without"] - 1) for *_, v in rows]
    dif = [v["with"] - v["without"] for *_, v in rows]
    n_turns = rows[0][2]["n_turns"]
    label_w, x1, col = 232, 812, 912
    x0, lo, hi = PAD + label_w, 0.08, 0.44
    sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    top, row_h = 206, 42
    y_end = top + row_h * (len(rows) - 1) + 20
    h = y_end + 170
    body = [
        text(PAD, 50, f"On TopiOCQA follow-up questions, history= adds {min(pct):.0f}–{max(pct):.0f}%",
             23, INK, 650),
        text(PAD, 80, f"nDCG@10 on TopiOCQA (English): {n_turns:,} turns of real human conversations, "
                      "each after an earlier question.", 15, INK2),
        text(PAD, 101, "Baseline: the follow-up alone, already cleaned. Same row order as the noise chart.", 15, INK2),
        *legend(140, "follow-up alone: to_query(message)", "with history: to_query(message, history=earlier_messages)"),
        text(col, top - 22, "relative gain", 13, INK2, 400, "end"),
    ]
    for t in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        body.append(f'<line x1="{sx(t):.1f}" y1="{top - 14}" x2="{sx(t):.1f}" y2="{y_end}" stroke="{GRID}" stroke-width="1"/>')
        body.append(text(sx(t), y_end + 20, f"{t:.2f}", 13, INK2, 400, "middle", True))
    body.append(text((x0 + x1) / 2, y_end + 42, "nDCG@10 (higher is better)", 13, INK2, 400, "middle"))
    for j, (name, kind, v) in enumerate(rows):
        y = top + row_h * j
        body += dumbbell(sx(v["without"]), sx(v["with"]), y)
        body.append(text(col, y + 5, f"+{pct[j]:.0f}%", 16, INK, 650, "end", True))
        body.append(text(PAD, y + 1, name, 15, INK, 550))
        body.append(text(PAD, y + 18, kind, 13, INK2))
    foot = y_end + 80
    body += [
        text(PAD, foot, f"Every gain is significant (95% CI above zero, whole conversations resampled). Bar length is the absolute "
                        f"change, +{min(dif):.2f} to +{max(dif):.2f}.", 13, INK2),
        text(PAD, foot + 20, "In-sample: the rule was tuned on these turns. "
                             "On new ones (MTRAG, BM25) the gain was "
                             "only +0.018, not significant.", 13, INK2),
        text(PAD, foot + 40, "The corpus is a 20,000-passage subset holding every gold passage, so absolute "
                             "scores run high: compare the two dots in a row.", 13, INK2),
        text(PAD, foot + 60, "The cost: a new question sent with unrelated history loses up to 0.013 nDCG@10 "
                             "(docs/diy-vs-nrag.md).", 13, INK2),
    ]
    return card(h, body, "Dumbbell chart: nDCG@10 on TopiOCQA follow-up turns without and with history, "
                         "for 8 retrievers.")


def to_png(svg: Path) -> None:
    """2x PNG via QuickLook (it renders into a square canvas; sips crops the middle)."""
    w = 2 * W
    h = round(float(svg.read_text().split('viewBox="0 0 ', 1)[1].split('"', 1)[0].split()[1]) * w / W)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["qlmanage", "-t", "-s", str(w), "-o", tmp, str(svg)], check=True, capture_output=True)
        out = Path(tmp) / (svg.name + ".png")
        subprocess.run(["sips", "-c", str(h), str(w), str(out), "--out", str(svg.with_suffix(".png"))],
                       check=True, capture_output=True)


def main() -> None:
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    for name, svg in (("bench-noise.svg", noise_chart(data)), ("bench-history.svg", history_chart(data))):
        path = ASSETS / name
        path.write_text(svg, encoding="utf-8")
        if "--png" in sys.argv:
            to_png(path)
        print(path)


if __name__ == "__main__":
    main()
