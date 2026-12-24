"""Draw the README charts from the saved results in benchmarks/results/ (stdlib only).

    python benchmarks/readme_charts.py           # writes assets/bench-{noise,history,index}.svg
    python benchmarks/readme_charts.py --png     # also renders 2x PNGs with headless Chrome

The README embeds the PNGs, because PyPI does not render SVG images. The charts are set in Inter
and JetBrains Mono: install both before rendering, or the labels fall back to another width.
"""

# ruff: noqa: RUF001  (en dashes and the minus sign are the charts' typography)
from __future__ import annotations

import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
ASSETS = ROOT / "assets"

# The banner's colors. Amber is always "with NRAG"; everything it is compared with is gray.
GROUND, RULE, GRID = "#0f0f0e", "#3a3936", "#2a2a28"
INK, INK2, GRAY, AMBER = "#f3f2ed", "#b3b1aa", "#8f8d86", "#e8ad48"
SANS = "Inter,system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
MONO = "'JetBrains Mono',ui-monospace,Menlo,Consolas,monospace"
W, PAD = 960, 40

EN = ("scifact", "nfcorpus", "fiqa")
LEVELS = ("light", "medium", "heavy")
NAMES = {
    "bm25": "BM25",
    "tfidf": "TF-IDF",
    "all-minilm-l6-v2": "MiniLM-L6",
    "bge-base-en-v1.5": "bge-base-en",
    "bge-m3": "bge-m3",
    "text-embedding-3-small": "OpenAI 3-small",
    "multilingual-e5-large": "e5-large",
    "qwen3-embedding-4b": "Qwen3 4B",
}
ENGLISH_ONLY = ("all-minilm-l6-v2", "bge-base-en-v1.5")
LEXICAL = ("bm25", "tfidf")

# nDCG@10 of BM25 on 339 follow-ups from MTRAG's cloud and government conversations, as in the README
# (benchmarks/mtrag_bench.py at commit b47affb; its results are not saved in this repository).
MTRAG = {"alone": 0.218, "history": 0.235, "pronoun": 0.228, "human": 0.245}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=13, fill=INK2, weight=400, anchor="start", font=None) -> str:
    """`code` between backticks is set in the mono face."""
    runs = []
    for i, part in enumerate(s.split("`")):
        if part:
            runs.append(f'<tspan font-family="{MONO}" font-size="{size * 0.94:.1f}">{esc(part)}</tspan>' if i % 2 else esc(part))
    face = f' font-family="{font}"' if font else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{face}>{"".join(runs)}</text>')


def line(x1, y1, x2, y2, stroke=GRID, width=1.0) -> str:
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linecap="round"/>')


def path(points, stroke, width) -> str:
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return (f'<polyline points="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"/>')


def dot(x, y, fill, r=4.5) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{GROUND}" stroke-width="2"/>'


def ring(x, y, r=4.5) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{GROUND}" stroke="{INK2}" stroke-width="1.8"/>'


def spread(ys: list[float], gap: float) -> list[float]:
    """Move label positions apart until neighbors are `gap` px from each other, order kept."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for _ in range(200):
        for a, b in itertools.pairwise(order):
            short = gap - (out[b] - out[a])
            if short > 0:
                out[a] -= short / 2
                out[b] += short / 2
    return out


def card(h: float, body: list[str], label: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h:.0f}" '
            f'role="img" aria-label="{esc(label)}" font-family="{SANS}">\n'
            f'<rect width="{W}" height="{h:.0f}" fill="{GROUND}"/>\n' + "\n".join(body) + "\n</svg>\n")


def head(title: list[str]) -> list[str]:
    return [text(PAD, 52 + 29 * i, t, 22, INK, 600) for i, t in enumerate(title)]


def kept(data: dict, sets: tuple[str, ...], arm: str) -> dict[str, list[float]]:
    """Per retriever, the % of its original score left at no, light, medium and heavy noise.
    Pooled: mean nDCG@10 over the sets, then the ratio."""
    out = {}
    for key in NAMES:
        if sets != EN and key in ENGLISH_ONLY:
            continue
        r = data["retrievers"][key]
        raw = sum(r[d]["raw"] for d in sets)
        out[key] = [100.0] + [100 * sum(r[d][lv][arm] for d in sets) / raw for lv in LEVELS]
    return out


def noise_chart(data: dict) -> str:
    rows = [("English", "scifact, nfcorpus and fiqa, averaged", EN, 65),
            ("Thai", "MIRACL-th", ("miracl-th",), 45)]
    thai = [kept(data, ("miracl-th",), arm)["bm25"][3] for arm in ("noisy", "clean_noisy")]
    if not 49.5 <= thai[0] < 50.5:
        raise ValueError(f"the title says half, BM25 keeps {thai[0]:.1f}%")
    px, run = 5.0, 250
    cols = [("As typed", "noisy", GRAY, 84), ("After `to_query()`", "clean_noisy", AMBER, 526)]
    body = head(["Heavy chat noise halves BM25’s score on Thai questions.",
                 f"After `to_query()` it is back to {thai[1]:.0f}% of the original."])
    body.append(text(PAD, 111, "One line per retriever: nDCG@10 as a % of its own score on the clean question, as more noise is added.", 14))
    top = 196
    for col, _, color, x0 in cols:
        body.append(text(x0, 152, col, 15, AMBER if color == AMBER else INK, 600))
    for lang, sets_name, sets, lo in rows:
        y_of = lambda v, top=top: top + (100 - v) * px  # noqa: E731
        bottom = y_of(lo)
        for _, arm, color, x0 in cols:
            xs = [x0 + run * i / 3 for i in range(4)]
            for t in range(100, lo - 1, -10):
                body.append(line(x0, y_of(t), x0 + run, y_of(t), RULE if t == 100 else GRID))
                if arm == "noisy":
                    body.append(text(x0 - 10, y_of(t) + 4, f"{t}%" if t == 100 else f"{t}", 12, INK2, anchor="end"))
            for x, lv in zip(xs, ("none", *LEVELS), strict=False):
                body.append(text(x, bottom + 16, lv, 12, INK2, anchor="middle"))
            series = kept(data, sets, arm)
            for key, vals in sorted(series.items(), key=lambda kv: kv[0] == "bm25"):
                main = key == "bm25"
                ink = color if arm != "noisy" else (INK if main else GRAY)
                pts = [(x, y_of(v)) for x, v in zip(xs, vals, strict=False)]
                body.append(path(pts, ink, 2.6 if main else 1.3))
                body.append(dot(*pts[-1], ink, 5 if main else 3.6))
            ends = [(y_of(v[3]), f"{v[3]:.0f}", NAMES[k], k == "bm25") for k, v in series.items()]
            if arm != "noisy":  # the lines end together, so one label covers all but BM25
                rest = [v[3] for k, v in series.items() if k != "bm25"]
                count = {7: "seven", 5: "five"}[len(rest)]
                ends = [e for e in ends if e[3]]
                ends.append((y_of(max(rest)), f"{min(rest):.0f}–{max(rest):.0f}", f"the other {count}", False))
            for (_, value, name, main), y in zip(ends, spread([e[0] for e in ends], 15), strict=False):
                style = (12.5, INK if main else INK2, 600 if main else 400)
                x = x0 + run + 12
                body += [text(x, y + 4, value, *style), text(x + (22 if arm == "noisy" else 48), y + 4, name, *style)]
        body.append(text(cols[0][3], top - 14, lang, 13, INK, 600))
        body.append(text(cols[0][3] + (56 if lang == "English" else 36), top - 14, sets_name, 13))
        top = bottom + 72
    h = top + 48
    body += [text(PAD, h - 58, "The noise is greetings, thanks, polite particles, emoji and stretched letters, added by a script, "
                               "not typed by users.", 12.5),
             text(PAD, h - 38, "The Thai row leaves out the two English-only embedders.", 12.5)]
    return card(h, body, "Line charts of the share of nDCG@10 that 8 retrievers keep as chat noise rises, as typed and "
                         "after to_query(), for English and Thai.")


def history_chart(data: dict) -> str:
    hist = {k: data["history"][k]["followups"] for k in NAMES}
    n_turns = hist["bm25"]["n_turns"]
    top, px, lo, hi, run = 196, 1000, 0.08, 0.40, 220
    y_of = lambda v: top + (hi - v) * px  # noqa: E731
    bottom = y_of(lo)
    xa, xb = 84, 520
    body = head(["Adding earlier messages doubles BM25’s score on the",
                 "conversations the rule was built on, and barely moves it on new ones."])
    body.append(text(PAD, 111, "nDCG@10 on follow-up questions such as “who directed it?”. Both panels share one scale.", 14))
    for x0, name, note in ((xa, "Conversations used to build the rule", f"TopiOCQA, {n_turns:,} follow-ups"),
                           (xb, "New conversations", "MTRAG, 339 follow-ups, BM25 only")):
        body += [text(x0, 152, name, 15, INK, 600), text(x0, 172, note, 13)]
        for i in range(10, 41, 5):
            body.append(line(x0, y_of(i / 100), x0 + run, y_of(i / 100)))
            if x0 == xa:
                body.append(text(x0 - 10, y_of(i / 100) + 4, f"{i / 100:.2f}", 12, INK2, anchor="end"))
        body += [text(x0, bottom + 20, "question alone", 12, INK2), text(x0 + run, bottom + 20, "with history", 12, INK2, anchor="end")]
    best = max((v["without"], k) for k, v in hist.items())
    for key, v in sorted(hist.items(), key=lambda kv: kv[0] == "bm25"):
        main = key == "bm25"
        ink = AMBER if main else GRAY
        a, b = (xa, y_of(v["without"])), (xa + run, y_of(v["with"]))
        body += [path([a, b], ink, 2.8 if main else 1.3), dot(*a, ink, 5 if main else 3.6), dot(*b, ink, 5 if main else 3.6)]
    keys = list(hist)
    for key, y in zip(keys, spread([y_of(hist[k]["with"]) for k in keys], 15), strict=False):
        main = key == "bm25"
        style = (12.5, INK if main else INK2, 600 if main else 400)
        body += [text(xa + run + 12, y + 4, f"{hist[key]['with']:.2f}", *style),
                 text(xa + run + 44, y + 4, NAMES[key], *style)]
    start = (xb, y_of(MTRAG["alone"]))
    ends = [("history", "NRAG history"), ("pronoun", "simple pronoun rule"), ("human", "rewritten by hand")]
    for key, _ in reversed(ends):
        main = key == "history"
        b = (xb + run, y_of(MTRAG[key]))
        body += [path([start, b], AMBER if main else GRAY, 2.8 if main else 1.3), dot(*b, AMBER if main else GRAY, 5 if main else 3.6)]
    body.append(dot(*start, AMBER, 5))
    for (key, name), y in zip(ends, spread([y_of(MTRAG[k]) for k, _ in ends], 16), strict=False):
        main = key == "history"
        style = (12.5, INK if main else INK2, 600 if main else 400)
        body += [text(xb + run + 12, y + 4, f"{MTRAG[key]:.3f}", *style)]
        body += [text(xb + run + 54, y + 4, name, *style)]
    above = sum(v["with"] > best[0] for v in hist.values())
    h = bottom + 122
    body += [
        text(PAD, h - 62, f"On the left, with history, {above} of 8 retrievers pass {NAMES[best[1]]}’s score without it "
                          f"({best[0]:.2f}), the best of the eight.", 12.5),
        text(PAD, h - 42, "On the right, the gain is +0.018 with a 95% interval of −0.002 to +0.039, so it may be zero. "
                          "Rewriting by hand adds 0.027.", 12.5),
    ]
    return card(h, body, "Slope charts of nDCG@10 without and with history: 8 retrievers on TopiOCQA, and BM25 on MTRAG.")


def index_chart(data: dict, bench: dict) -> str:
    mean = {(sec, m["where"], m["name"]): m["ndcg@10"] for sec in ("quality", "thai", "posts") for m in bench[sec]["means"]}
    ci = {(sec, m["where"], m["name"]): m for sec in ("thai", "posts") for m in bench[sec]["ci"] if m["metric"] == "ndcg@10"}
    rows = []  # name, note, dataset, BM25, 0.4.0, main, change
    for where, name, note in (("th-forum", "Web forum posts", "Thai, real posts"),
                              ("th-health", "Health questions", "Thai, real posts")):
        rows.append((name, note, where, mean["posts", where, "BM25"], mean["posts", where, "0.4.0"],
                     mean["posts", where, "Index()"], ci["posts", where, "Index() - 0.4.0"]))
    rows.append(("Wikipedia", "Thai, MIRACL-th sample", "miracl-th", mean["quality", "miracl-th", "BM25 raw"],
                 mean["thai", "miracl-th", "0.4.0"], mean["thai", "miracl-th", "now"], ci["thai", "miracl-th", "now - 0.4.0"]))
    for where, name in (("scifact", "Scientific claims"), ("nfcorpus", "Nutrition"), ("fiqa", "Finance")):
        now = mean["quality", where, "Index() raw"]  # English rankings are the same as in 0.4.0 (CHANGELOG)
        rows.append((name, f"English, {where}", where, mean["quality", where, "BM25 raw"], now, now, None))
    x0, x1, hi, top, step = 230, 770, 0.9, 188, 54
    sx = lambda v: x0 + v / hi * (x1 - x0)  # noqa: E731
    bottom = top + step * (len(rows) - 1) + 44
    forum = rows[0]
    body = head([f"On Thai forum posts, `Index()` went from {forum[4]:.2f} to {forum[5]:.2f}.",
                 "Most embedders still find more, and English is unchanged."])
    body.append(text(PAD, 111, "nDCG@10 of search with no model, version 0.4.0 against the code now on `main`.", 14))
    for i in range(0, 10, 2):
        body += [line(sx(i / 10), top - 11, sx(i / 10), bottom), text(sx(i / 10), bottom + 18, f"{i / 10:.1f}", 12, INK2, anchor="middle")]
    body.append(text(W - PAD, top - 18, "since 0.4.0", 12, INK2, anchor="end"))
    for j, (name, note, where, bm25, old, new, diff) in enumerate(rows):
        y = top + step * j + (16 if j >= 3 else 0)
        if j == 3:
            body.append(line(PAD, y - 33, W - PAD, y - 33, RULE))
        body += [text(PAD, y, name, 14, INK, 600), text(PAD, y + 17, note, 12.5)]
        for key in NAMES:
            if key in LEXICAL or (where not in EN and key in ENGLISH_ONLY):
                continue
            x = sx(data["retrievers"][key][where]["raw"])
            body.append(line(x, y - 8, x, y + 8, GRAY, 1.6))
        if diff:
            body.append(line(sx(old), y, sx(new), y, AMBER, 3))
            body.append(ring(sx(old), y))
        body.append(dot(sx(new), y, AMBER, 6))
        body.append(f'<path d="M{sx(bm25):.1f} {y - 5:.1f}l5 5l-5 5l-5 -5z" fill="{INK2}" stroke="{GROUND}" stroke-width="1.5"/>')
        if not diff:
            change, sub = "same", ""
        else:
            change = f"+{diff['diff']:.3f}"
            sub = "" if diff["lo"] > 0 else "may be zero"
        body.append(text(W - PAD, y + (0 if sub else 5), change, 15, INK if diff and not sub else INK2, 600 if diff and not sub else 400, "end"))
        if sub:
            body.append(text(W - PAD, y + 17, sub, 12.5, INK2, anchor="end"))
    y = top - 18  # name the marks once, on the first row
    body += [text(sx(forum[3]) + 8, y, "plain BM25", 12, INK2, anchor="end"), text(sx(forum[4]), y, "0.4.0", 12, INK2, anchor="middle"),
             text(sx(forum[5]), y, "main", 12, AMBER, 600, "middle"), text(sx(0.36), y, "embedders", 12, INK2, anchor="middle")]
    h = bottom + 92
    body += [
        text(PAD, h - 42, "Gray ticks: six embedders on English, the four multilingual ones on Thai. On the real posts, only "
                          "a post’s own answer counts as correct.", 12.5),
    ]
    return card(h, body, "Dot chart of nDCG@10 for plain BM25, Index() in 0.4.0 and on main, and the embedders, on 6 datasets.")


def to_png(svg: Path) -> None:
    chrome = next(filter(None, map(shutil.which, (
        "google-chrome", "chromium", "chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"))), None)
    if chrome is None:
        sys.exit("--png needs Google Chrome or Chromium")
    h = svg.read_text(encoding="utf-8").split('viewBox="0 0 ', 1)[1].split('"', 1)[0].split()[1]
    subprocess.run([chrome, "--headless", "--no-sandbox", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size={W},{h}", f"--screenshot={svg.with_suffix('.png')}", svg.as_uri()],
                   check=True, capture_output=True)


def main() -> None:
    data = json.loads((RESULTS / "readme_summary.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS / "retrieve_bench.json").read_text(encoding="utf-8"))
    charts = {"bench-noise.svg": noise_chart(data), "bench-history.svg": history_chart(data),
              "bench-index.svg": index_chart(data, bench)}
    for name, svg in charts.items():
        out = ASSETS / name
        out.write_text(svg, encoding="utf-8")
        if "--png" in sys.argv:
            to_png(out)
        print(out)


if __name__ == "__main__":
    main()
