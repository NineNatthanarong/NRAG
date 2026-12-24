"""Draw the README charts from the saved results in benchmarks/results/ (stdlib only).

    python benchmarks/readme_charts.py           # writes assets/bench-{noise,models,history,index}.svg
    python benchmarks/readme_charts.py --png     # also renders 2x PNGs with headless Chrome

bench-models has one row per retriever, with its score without NRAG in gray and with NRAG in amber.
The others are two blocks of "without NRAG" against "with NRAG" bars, with the gain as the largest thing. The README embeds the PNGs, because PyPI does not render SVG images. The charts are set in Inter:
install it before rendering, or the labels fall back to another width.
"""

# ruff: noqa: RUF001  (en dashes and the multiplication sign are the charts' typography)
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
ASSETS = ROOT / "assets"

# The banner's colors. Amber is always "with NRAG"; everything it is compared with is gray.
GROUND, GRID, INK, INK2, GRAY, AMBER = "#0f0f0e", "#2a2a28", "#f3f2ed", "#b3b1aa", "#5e5d57", "#e8ad48"
SANS = "Inter,system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
W, PAD, COL = 960, 40, 410
EN = ("scifact", "nfcorpus", "fiqa")
ENGLISH_ONLY = ("all-minilm-l6-v2", "bge-base-en-v1.5")
LEXICAL = ("bm25", "tfidf")
NAMES = {
    "bm25": "BM25",
    "tfidf": "TF-IDF",
    "all-minilm-l6-v2": "all-MiniLM-L6-v2",
    "bge-base-en-v1.5": "bge-base-en-v1.5",
    "bge-m3": "bge-m3",
    "text-embedding-3-small": "text-embedding-3-small",
    "multilingual-e5-large": "multilingual-e5-large",
    "qwen3-embedding-4b": "Qwen3-Embedding-4B",
}

# nDCG@10 of BM25 on 339 follow-ups from MTRAG's cloud and government conversations, as in the README
# (benchmarks/mtrag_bench.py at commit b47affb; its results are not saved in this repository).
MTRAG = {"alone": 0.218, "history": 0.235}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=15, fill=INK2, weight=400, anchor="start") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{esc(s)}</text>')


def svg(h: float, body: list[str], label: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h:.0f}" '
            f'role="img" aria-label="{esc(label)}" font-family="{SANS}">\n'
            f'<rect width="{W}" height="{h:.0f}" fill="{GROUND}"/>\n' + "\n".join(body) + "\n</svg>\n")


def percent(without: float, with_: float) -> str:
    return f"+{100 * (with_ / without - 1):.0f}%"


def times(without: float, with_: float) -> str:
    return f"{with_ / without:.1f}".removesuffix(".0") + "×"


def block(x, title, gain, gain_note, bars, scale, proven=True) -> list[str]:
    """One comparison. bars: (label, value), the last one with NRAG; all bars share `scale`, from zero."""
    out = [text(x, 134, title, 17, INK, 600),
           text(x - 4, 222, gain, 88, AMBER if proven else INK2, 700),
           text(x, 254, gain_note, 15)]
    label_w, room = 116, COL - 116 - 58
    for i, (label, value) in enumerate(bars):
        y, last = 280 + 40 * i, i == len(bars) - 1
        w = value / scale * room
        out += [text(x, y + 20, label, 15, INK if last else INK2, 600 if last else 400),
                f'<rect x="{x + label_w}" y="{y}" width="{w:.1f}" height="30" rx="3" fill="{AMBER if last else GRAY}"/>',
                text(x + label_w + w + 10, y + 20, f"{value:.3f}", 15, INK if last else INK2, 600 if last else 400)]
    return out


def chart(title: str, blocks: list[tuple], notes: list[str], label: str) -> str:
    rows = max(len(b[3]) for b in blocks)
    scale = max(value for b in blocks for _, value in b[3])
    foot = 280 + 40 * rows + 34
    h = foot + 24 * (len(notes) - 1) + 34
    body = [text(PAD, 58, title, 27, INK, 650),
            text(PAD, 86, "Search score (nDCG@10): how high the right answers rank. Longer is better.", 15)]
    for x, b in zip((PAD, W - PAD - COL), blocks, strict=True):
        body += block(x, *b[:4], scale, *b[4:])
    body += [text(PAD, foot + 24 * i, note, 14.5) for i, note in enumerate(notes)]
    return svg(h, body, label)


def heavy(data: dict, key: str, sets: tuple[str, ...]) -> tuple[float, float]:
    """Mean nDCG@10 over the sets at heavy noise: as typed, and after to_query()."""
    rows = [data["retrievers"][key][d]["heavy"] for d in sets]
    return tuple(sum(r[arm] for r in rows) / len(rows) for arm in ("noisy", "clean_noisy"))


def noise_chart(data: dict) -> str:
    thai, english = heavy(data, "bm25", ("miracl-th",)), heavy(data, "bm25", EN)
    span = {}
    for name, sets, skip in (("en", EN, LEXICAL), ("th", ("miracl-th",), LEXICAL + ENGLISH_ONLY)):
        gains = [b / a - 1 for a, b in (heavy(data, k, sets) for k in data["retrievers"] if k not in skip)]
        span[name] = f"+{100 * min(gains):.0f}% to +{100 * max(gains):.0f}%"
    names = ("Without NRAG", "With NRAG")
    return chart(
        "NRAG makes search work better on very messy messages",
        [("Thai messages", percent(*thai), "better search score", list(zip(names, thai, strict=True))),
         ("English messages", percent(*english), "better search score", list(zip(names, english, strict=True)))],
        ["Keyword search (BM25) on questions with a lot of greetings, emoji and stretched letters added by a script.",
         f"Embedding models gain less: {span['th']} in Thai, {span['en']} in English. Tidy messages barely change."],
        "Bar chart: BM25 search score on messages with heavy chat noise, without and with NRAG, in Thai and English.")


def models_chart(data: dict) -> str:
    rows = []  # key, % of the original score as typed, % after to_query()
    for key in NAMES:
        raw = sum(data["retrievers"][key][d]["raw"] for d in EN) / len(EN)
        rows.append((key, *(100 * v / raw for v in heavy(data, key, EN))))
    rows.sort(key=lambda t: t[1] / t[2])  # largest gain first
    lo, x0, x1, top, step = 60, 268, 896, 182, 47
    if min(before for _, before, _ in rows) < lo:
        raise ValueError(f"a score is below the axis, which starts at {lo}%")
    sx = lambda v: x0 + (v - lo) / (100 - lo) * (x1 - x0)  # noqa: E731
    bottom = top + step * (len(rows) - 1) + 30
    body = [text(PAD, 58, "With NRAG, messy messages score almost like clean ones", 27, INK, 650),
            text(PAD, 86, "Search score, as a % of what the same model gets when the question is clean.", 15)]
    for t in range(lo, 101, 10):
        body += [f'<rect x="{sx(t) - 0.5:.1f}" y="{top - 24}" width="1" height="{bottom - top + 24}" fill="{INK2 if t == 100 else GRID}"/>',
                 text(sx(t), bottom + 20, f"{t}%", 14, anchor="middle")]
    body.append(text(W - PAD, bottom + 39, "clean question", 14, anchor="end"))
    for i, (key, before, after) in enumerate(rows):
        y, a, b = top + step * i, sx(before), sx(after)
        if i == 0:  # name the two marks where the eye lands first
            body += [text(a, y - 32, "Without NRAG", 16, INK, 600, "middle"), text(b, y - 32, "With NRAG", 16, AMBER, 700, "middle")]
        body += [text(PAD, y + 5, NAMES[key], 15, INK, 600),
                 f'<path d="M{a + 26:.1f} {y}H{b - 34:.1f}" stroke="{INK2}" stroke-width="2"/>',
                 f'<path d="M{b - 27:.1f} {y}l-10 -6v12z" fill="{INK2}"/>']
        for x, value, fill, ink in ((a, before, GRAY, INK), (b, after, AMBER, GROUND)):
            body += [f'<rect x="{x - 24:.1f}" y="{y - 16}" width="48" height="32" rx="6" fill="{fill}"/>',
                     text(x, y + 5.5, f"{value:.0f}%", 16, ink, 700, "middle")]
    foot = bottom + 78
    body += [text(PAD, foot, "Messy = a lot of greetings, thanks, emoji and stretched letters, added by a script to English questions.", 14.5),
             text(PAD, foot + 24, "Score is nDCG@10, averaged over scifact, nfcorpus and fiqa. With NRAG = after to_query().", 14.5)]
    return svg(foot + 58, body, "Before and after chart, 60 to 100%: nDCG@10 of 8 retrievers on English messages with heavy chat "
                                "noise, without and with to_query(), as a share of the score on the clean question.")


def history_chart(data: dict) -> str:
    v = data["history"]["bm25"]["followups"]
    seen, new = (v["without"], v["with"]), (MTRAG["alone"], MTRAG["history"])
    names = ("Question only", "With history")
    return chart(
        "NRAG can add earlier messages to a follow-up question",
        [("Conversations the rule was built on", percent(*seen), "better search score", list(zip(names, seen, strict=True))),
         ("New conversations", percent(*new), "not proven: the real gain may be zero", list(zip(names, new, strict=True)), False)],
        ["Keyword search (BM25) on follow-ups such as “who directed it?”.",
         f"Left: TopiOCQA, {v['n_turns']:,} questions. Right: MTRAG, 339 questions."],
        "Bar chart: BM25 search score on follow-up questions, alone and with history, on TopiOCQA and on MTRAG.")


def index_chart(bench: dict) -> str:
    posts = {(m["where"], m["name"]): m["ndcg@10"] for m in bench["posts"]["means"]}
    quality = {(m["where"], m["name"]): m["ndcg@10"] for m in bench["quality"]["means"]}
    blocks = []
    for where, name in (("th-forum", "Thai web forum posts"), ("th-health", "Thai health questions")):
        plain, new = (posts[where, k] for k in ("BM25", "Index()"))
        blocks.append((name, times(plain, new), "the score of plain keyword search",
                       [("Plain BM25", plain), ("NRAG Index()", new)]))
    gain = {d: 100 * (quality[d, "Index() raw"] / quality[d, "BM25 raw"] - 1) for d in (*EN, "miracl-th")}
    english = [gain[d] for d in EN]
    return chart(
        "NRAG’s own search finds more in real Thai posts",
        blocks,
        [f"The gain is smaller elsewhere: +{gain['miracl-th']:.0f}% on Thai Wikipedia, +{min(english):.0f}% to "
         f"+{max(english):.0f}% on English.",
         "No model is used. Most multilingual embedding models still score higher."],
        "Bar chart: search score on real Thai posts for plain BM25 and NRAG's Index().")


def to_png(path: Path) -> None:
    chrome = next(filter(None, map(shutil.which, (
        "google-chrome", "chromium", "chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"))), None)
    if chrome is None:
        sys.exit("--png needs Google Chrome or Chromium")
    h = path.read_text(encoding="utf-8").split('viewBox="0 0 ', 1)[1].split('"', 1)[0].split()[1]
    subprocess.run([chrome, "--headless", "--no-sandbox", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size={W},{h}", f"--screenshot={path.with_suffix('.png')}", path.as_uri()],
                   check=True, capture_output=True)


def main() -> None:
    data = json.loads((RESULTS / "readme_summary.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS / "retrieve_bench.json").read_text(encoding="utf-8"))
    charts = {"bench-noise.svg": noise_chart(data), "bench-models.svg": models_chart(data),
              "bench-history.svg": history_chart(data),
              "bench-index.svg": index_chart(bench)}
    for name, content in charts.items():
        out = ASSETS / name
        out.write_text(content, encoding="utf-8")
        if "--png" in sys.argv:
            to_png(out)
        print(out)


if __name__ == "__main__":
    main()
