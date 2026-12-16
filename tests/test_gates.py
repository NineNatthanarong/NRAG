from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from gates import build_cells, conv_verdict, phase0_verdict, phase2_verdict, verdict_lines


def cell(dataset, raw, noisy, lang="en", embedder="te3-small", **kw):
    return {
        "dataset": dataset,
        "embedder": embedder,
        "lang": lang,
        "raw": raw,
        "noisy": noisy,
        **kw,
    }


def test_pivot_when_all_gaps_small():
    cells = [cell("scifact", 0.70, 0.696), cell("miracl-th", 0.50, 0.491, lang="th")]
    assert phase0_verdict(cells) == "pivot"


def test_continue_when_any_english_gap():
    cells = [
        cell("scifact", 0.70, 0.67),
        cell("fiqa", 0.40, 0.399),
        cell("miracl-th", 0.50, 0.45, lang="th"),
    ]
    assert phase0_verdict(cells) == "continue"


def test_thai_only():
    cells = [cell("scifact", 0.70, 0.695), cell("miracl-th", 0.50, 0.44, lang="th")]
    assert phase0_verdict(cells) == "thai_only"


def _ship_cells():
    a = cell("scifact", 0.70, 0.60, clean_noisy=0.66, clean_raw=0.699)
    b = cell("nfcorpus", 0.30, 0.295, clean_noisy=0.295, clean_raw=0.299)
    return a, b


def test_ship():
    assert phase2_verdict(list(_ship_cells())) == ("ship", [])


def test_fail_recovery():
    a, b = _ship_cells()
    a["clean_noisy"] = 0.64  # 40% of the 0.10 gap
    verdict, reasons = phase2_verdict([a, b])
    assert verdict == "fail"
    assert len(reasons) == 1 and "scifact" in reasons[0] and "recover" in reasons[0]


def test_fail_harm():
    a, b = _ship_cells()
    a["clean_raw"] = 0.697  # below raw - 0.002 = 0.698
    verdict, reasons = phase2_verdict([a, b])
    assert verdict == "fail"
    assert len(reasons) == 1 and "scifact" in reasons[0] and "to_query(raw)" in reasons[0]


def test_conv_verdict():
    assert conv_verdict({"a": 0.52, "b": 0.405}, {"a": 0.50, "b": 0.40}) is False
    assert conv_verdict({"a": 0.52, "b": 0.42}, {"a": 0.50, "b": 0.40}) is True


def test_build_cells_pairs_arms_per_dataset_and_embedder():
    rows = [
        {
            "phase": 2,
            "dataset": "scifact",
            "lang": "en",
            "embedder": "te3-small",
            "level": "medium",
            "arm": arm,
            "metrics": {"ndcg@10": v},
        }
        for arm, v in [("raw", 0.7), ("noisy", 0.6), ("clean_noisy", 0.66), ("clean_raw", 0.699)]
    ] + [
        {
            "phase": 2,
            "dataset": "scifact",
            "lang": "en",
            "embedder": "te3-small",
            "level": "light",
            "arm": "noisy",
            "metrics": {"ndcg@10": 0.69},
        },
    ]
    cells = build_cells(rows, "medium")
    assert cells == [
        {
            "dataset": "scifact",
            "embedder": "te3-small",
            "lang": "en",
            "raw": 0.7,
            "noisy": 0.6,
            "clean_noisy": 0.66,
            "clean_raw": 0.699,
        }
    ]


def _row(dataset, arm, v, level="medium", embedder="te3-small", cleaner=None, noiser=None):
    r = {
        "phase": 2,
        "dataset": dataset,
        "lang": "en",
        "embedder": embedder,
        "level": level if arm in ("noisy", "clean_noisy") else None,
        "arm": arm,
        "metrics": {"ndcg@10": v},
    }
    if cleaner:
        r["cleaner"] = cleaner
    if noiser:
        r["noiser"] = noiser
    return r


def test_build_cells_ignores_clean_arms_from_an_older_cleaner():
    rows = []
    for d in ("scifact", "fiqa"):
        rows += [
            _row(d, "raw", 0.7),
            _row(d, "noisy", 0.6),
            _row(d, "clean_noisy", 0.62, cleaner="v1"),
            _row(d, "clean_raw", 0.69, cleaner="v1"),
        ]
    rows += [
        _row("fiqa", "clean_noisy", 0.66, cleaner="v2"),
        _row("fiqa", "clean_raw", 0.7, cleaner="v2"),
    ]
    cells = {c["dataset"]: c for c in build_cells(rows, "medium")}
    assert "clean_noisy" not in cells["scifact"] and "clean_raw" not in cells["scifact"]
    assert cells["fiqa"]["clean_noisy"] == 0.66 and cells["fiqa"]["clean_raw"] == 0.7


EXPECTED = {("scifact", "te3-small"), ("fiqa", "te3-small")}


def test_verdict_lines_incomplete_when_a_cell_is_missing():
    cells = build_cells([_row("scifact", "raw", 0.7), _row("scifact", "noisy", 0.6)], "medium")
    lines = verdict_lines(cells, EXPECTED)
    assert len(lines) == 1 and "incomplete" in lines[0] and "fiqa/te3-small" in lines[0]


def test_verdict_lines_phase2_needs_clean_arms_everywhere():
    rows = [_row(d, a, v) for d in ("scifact", "fiqa") for a, v in (("raw", 0.7), ("noisy", 0.6))]
    rows += [
        _row("fiqa", "clean_noisy", 0.66, cleaner="v2"),
        _row("fiqa", "clean_raw", 0.7, cleaner="v2"),
    ]
    lines = verdict_lines(build_cells(rows, "medium"), EXPECTED)
    assert lines[0] == "**Phase 0 verdict:** `continue`"
    assert "incomplete" in lines[1] and "scifact/te3-small" in lines[1]


def test_verdict_lines_complete():
    rows = [
        _row(d, a, v, cleaner="v2" if a.startswith("clean") else None)
        for d in ("scifact", "fiqa")
        for a, v in (("raw", 0.7), ("noisy", 0.6), ("clean_noisy", 0.66), ("clean_raw", 0.7))
    ]
    lines = verdict_lines(build_cells(rows, "medium"), EXPECTED)
    assert lines == ["**Phase 0 verdict:** `continue`", "**Phase 2 verdict:** `ship`"]


def _phase2(d, noiser, clean_noisy=0.63):
    return [
        _row(d, "raw", 0.7),
        _row(d, "noisy", 0.6, noiser=noiser),
        _row(d, "clean_noisy", clean_noisy, cleaner="A", noiser=noiser),
        _row(d, "clean_raw", 0.7, cleaner="A"),
    ]


def test_new_noise_is_never_paired_with_clean_arms_of_the_old_noise():
    rows = [r for d in ("scifact", "fiqa") for r in _phase2(d, "n1")]  # recovers 30%: fail
    assert verdict_lines(build_cells(rows, "medium"), EXPECTED)[1] == "**Phase 2 verdict:** `fail`"
    # the noiser is edited and only phase 0 is re-run: new raw and noisy rows, no clean arms
    rows += [
        r
        for d in ("scifact", "fiqa")
        for r in (_row(d, "raw", 0.7), _row(d, "noisy", 0.55, noiser="n2"))
    ]
    cells = build_cells(rows, "medium")
    assert all("clean_noisy" not in c for c in cells)
    lines = verdict_lines(cells, EXPECTED)
    assert "incomplete" in lines[1] and "ship" not in lines[1]


def test_the_latest_rows_from_one_noise_are_paired():
    rows = [r for d in ("scifact", "fiqa") for r in _phase2(d, "n1")]
    rows += [r for d in ("scifact", "fiqa") for r in _phase2(d, "n2", clean_noisy=0.66)]
    cells = build_cells(rows, "medium")
    assert {c["clean_noisy"] for c in cells} == {0.66}
    assert verdict_lines(cells, EXPECTED)[1] == "**Phase 2 verdict:** `ship`"


def test_cells_outside_the_judged_models_are_not_judged():
    plan = {("scifact", "te3-small"), ("scifact", "qwen3-4b")}
    x = "mistralai/mistral-embed-2312"  # tried once with --models: rows stay forever
    rows = [
        _row("scifact", a, v, embedder=e)
        for _, e in sorted(plan)
        for a, v in (("raw", 0.70), ("noisy", 0.695))
    ]
    rows += [_row("scifact", "raw", 0.70, embedder=x), _row("scifact", "noisy", 0.60, embedder=x)]
    assert verdict_lines(build_cells(rows, "medium"), plan) == ["**Phase 0 verdict:** `pivot`"]
    rows += [
        _row("scifact", a, v, embedder=e, cleaner="A")
        for _, e in sorted(plan)
        for a, v in (("clean_noisy", 0.695), ("clean_raw", 0.70))
    ]
    assert verdict_lines(build_cells(rows, "medium"), plan)[1] == "**Phase 2 verdict:** `ship`"


def test_rows_of_an_older_setup_are_never_paired():
    old = [dict(r, setup="s1") for d in ("scifact", "fiqa") for r in _phase2(d, "n1", 0.66)]
    assert verdict_lines(build_cells(old, "medium"), EXPECTED)[1] == "**Phase 2 verdict:** `ship`"
    # K1, a prefix or the corpus sample changes; only phase 0 is re-run, on the same noise
    new = [
        dict(r, setup="s2")
        for d in ("scifact", "fiqa")
        for r in (_row(d, "raw", 0.65), _row(d, "noisy", 0.6, noiser="n1"))
    ]
    cells = build_cells(old + new, "medium")
    assert {(c["raw"], "clean_noisy" in c, "clean_raw" in c) for c in cells} == {
        (0.65, False, False)
    }
    assert verdict_lines(cells, EXPECTED) == ["**Phase 0 verdict:** `continue`"]  # no phase 2


def test_build_cells_carries_the_per_query_id_of_the_rows_it_picks():
    rows = [
        dict(_row("scifact", "raw", 0.7), pq="r1"),
        dict(_row("scifact", "noisy", 0.5), pq="n1"),
        dict(_row("scifact", "noisy", 0.6), pq="n2"),
        _row("scifact", "clean_raw", 0.7),
    ]
    (cell,) = build_cells(rows, "medium")
    assert cell["noisy"] == 0.6 and cell["pq"] == {"raw": "r1", "noisy": "n2"}
    (cell,) = build_cells([*rows, _row("scifact", "noisy", 0.4)], "medium")  # no sidecar id
    assert cell["noisy"] == 0.4 and cell["pq"] == {"raw": "r1"}
