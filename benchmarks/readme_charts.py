"""Draw the README charts from the saved results in benchmarks/results/ (stdlib only).

    python benchmarks/readme_charts.py           # writes assets/bench-{noise,models,history,index}.svg
    python benchmarks/readme_charts.py --png     # also renders 2x PNGs with headless Chrome

bench-models has one amber span per retriever, from the share of its original score left by the noise to the
share after to_query().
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
    "all-minilm-l6-v2": "MiniLM-L6",
    "bge-base-en-v1.5": "bge-base-en",
    "bge-m3": "bge-m3",
    "text-embedding-3-small": "OpenAI small",
    "multilingual-e5-large": "e5-large",
    "qwen3-embedding-4b": "Qwen3 4B",
}

# nDCG@10 of BM25 on 339 follow-ups from MTRAG's cloud and government conversations, as in the README
# (benchmarks/mtrag_bench.py at commit b47affb; its results are not saved in this repository).
MTRAG = {"alone": 0.218, "history": 0.235}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=15, fill=INK2, weight=400) -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}">{esc(s)}</text>'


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
    lo, px, x0, full = 60, 7.6, PAD + 58, 214  # the axis starts at 60, so only the span is drawn, not a bar from zero
    if min(before for _, before, _ in rows) < lo:
        raise ValueError(f"a score is below the axis, which starts at {lo}%")
    y_of = lambda v: full + (100 - v) * px  # noqa: E731
    step, w, base = (W - PAD - x0) / len(rows), 58, y_of(lo)
    body = [text(PAD, 58, "NRAG wins back most of what messy messages cost", 27, INK, 650),
            text(PAD, 86, "Each bar runs from the score of the messy message up to the score after to_query().", 15),
            text(PAD, 108, "100% = the same model on the original question, before the mess was added.", 15)]
    for t in range(lo, 101, 10):
        body += [f'<rect x="{x0}" y="{y_of(t) - 0.5:.1f}" width="{W - PAD - x0}" height="1" fill="{INK2 if t == 100 else GRID}"/>',
                 text(PAD, y_of(t) + 5, f"{t}%", 14)]
    for i, (key, before, after) in enumerate(rows):
        x = x0 + 14 + i * step
        body += [f'<rect x="{x:.1f}" y="{y_of(after):.1f}" width="{w}" height="{(after - before) * px:.1f}" rx="3" fill="{AMBER}"/>',
                 text(x, full - 24, percent(before, after), 28, AMBER, 700),
                 text(x + 11, y_of(after) + 21, f"{after:.0f}%", 15, GROUND, 650),
                 f'<rect x="{x + 7:.1f}" y="{y_of(before) + 5:.1f}" width="{w - 14}" height="20" fill="{GROUND}"/>',
                 text(x + 11, y_of(before) + 20, f"{before:.0f}%", 15),
                 text(x, base + 28, NAMES[key], 13.5, INK, 600)]
    foot = base + 72
    body += [text(PAD, foot, "Top row: how much higher the score is after to_query(). Score is nDCG@10, averaged over scifact, "
                             "nfcorpus and fiqa.", 14.5),
             text(PAD, foot + 24, "The mess is a lot of greetings, thanks, emoji and stretched letters, added by a script to English "
                                  "questions.", 14.5)]
    return svg(foot + 58, body, "Range chart, 60 to 100%: nDCG@10 of 8 retrievers on English messages with heavy chat noise, as typed "
                                "and after to_query(), as a share of the score on the original question.")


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
