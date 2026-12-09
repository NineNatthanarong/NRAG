from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from gates import conv_verdict, phase0_verdict, phase2_verdict


def cell(dataset, raw, noisy, lang="en", embedder="te3-small", **kw):
    return {"dataset": dataset, "embedder": embedder, "lang": lang, "raw": raw, "noisy": noisy, **kw}


def test_pivot_when_all_gaps_small():
    cells = [cell("scifact", 0.70, 0.696), cell("miracl-th", 0.50, 0.491, lang="th")]
    assert phase0_verdict(cells) == "pivot"


def test_continue_when_any_english_gap():
    cells = [cell("scifact", 0.70, 0.67), cell("fiqa", 0.40, 0.399),
             cell("miracl-th", 0.50, 0.45, lang="th")]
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
    assert len(reasons) == 1 and "scifact" in reasons[0] and "clean(raw)" in reasons[0]


def test_conv_verdict():
    assert conv_verdict({"a": 0.52, "b": 0.405}, {"a": 0.50, "b": 0.40}) is False
    assert conv_verdict({"a": 0.52, "b": 0.42}, {"a": 0.50, "b": 0.40}) is True


def test_build_cells_pairs_arms_per_dataset_and_embedder():
    from clean_bench import build_cells

    rows = [
        {"phase": 2, "dataset": "scifact", "lang": "en", "embedder": "te3-small", "level": "medium",
         "arm": arm, "metrics": {"ndcg@10": v}}
        for arm, v in [("raw", 0.7), ("noisy", 0.6), ("clean_noisy", 0.66), ("clean_raw", 0.699)]
    ] + [
        {"phase": 2, "dataset": "scifact", "lang": "en", "embedder": "te3-small", "level": "light",
         "arm": "noisy", "metrics": {"ndcg@10": 0.69}},
    ]
    cells = build_cells(rows, "medium")
    assert cells == [{"dataset": "scifact", "embedder": "te3-small", "lang": "en", "raw": 0.7,
                      "noisy": 0.6, "clean_noisy": 0.66, "clean_raw": 0.699}]
