"""ADAPT.md is followed by agents that never install nrag: its cases, names and paths must hold."""

from __future__ import annotations

import importlib
import json
import re
import shutil
import sys
from operator import attrgetter
from pathlib import Path

import pytest

import nrag

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests/data/adapt_cases.json").read_text("utf-8"))
GUIDE = (ROOT / "ADAPT.md").read_text("utf-8")
README = (ROOT / "README.md").read_text("utf-8")


def _wrong(module) -> list[tuple[str, str]]:
    out = []
    for c in CASES:
        kwargs = {k: c[k] for k in ("history", "glossary") if k in c}
        got = getattr(module, c["call"])(c["text"], **kwargs)
        if got != c["expected"]:
            out.append((c["text"], got))
    return out


def test_cases_are_what_the_library_returns():
    assert _wrong(nrag) == []


def test_the_three_copied_files_work_alone(tmp_path, monkeypatch):
    package = tmp_path / "copied_rules"
    package.mkdir()
    for name in ("cleaner.py", "rules.py", "lexicon.py"):
        shutil.copy(ROOT / "nrag" / name, package)
    monkeypatch.syspath_prepend(str(tmp_path))
    copied = importlib.import_module("copied_rules.cleaner")
    assert Path(sys.modules["copied_rules.rules"].__file__).parent == package
    assert _wrong(copied) == []


def test_guide_describes_this_version():
    assert f"Describes NRAG {nrag.__version__}." in GUIDE


def test_guide_names_every_case_group():
    assert [r for r in {c["rule"] for c in CASES} if f"`{r}`" not in GUIDE] == []


@pytest.mark.parametrize("module", ["cleaner", "lexicon", "retrieve", "rules"])
def test_names_in_the_guide_exist(module):
    names = set(re.findall(rf"\b{module}\.(?!py\b)([A-Za-z_][\w.]*\w)", GUIDE))
    assert names
    for name in names:
        attrgetter(name)(importlib.import_module(f"nrag.{module}"))


def test_paths_in_the_guide_and_the_prompt_exist():
    text = GUIDE + README + (ROOT / "AGENTS.md").read_text("utf-8")
    paths = set(re.findall(r"`((?:nrag|tests|benchmarks)/[\w./]+)`", text))
    paths |= set(re.findall(r"NineNatthanarong/NRAG/(?:blob/|tree/)?main/([\w./-]+)", text))
    assert "ADAPT.md" in paths
    assert [p for p in paths if not (ROOT / p).exists()] == []
