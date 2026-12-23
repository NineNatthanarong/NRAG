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
from nrag import lexicon as lex
from nrag.rules import normalize

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests/data/adapt_cases.json").read_text("utf-8"))
GUIDE = (ROOT / "ADAPT.md").read_text("utf-8")
BLOCKS = re.findall(r"```python\n(.*?)```", GUIDE, re.S)
README = (ROOT / "README.md").read_text("utf-8")


def only_particles_lost(base: str, out: str) -> bool:
    words, kept = base.split(), out.split()
    return len(words) == len(kept) and all(
        k == w or any(w == k + p for p in lex.TH_PARTICLES)
        for w, k in zip(words, kept, strict=True)
    )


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


@pytest.mark.parametrize("block", BLOCKS[:-1], ids=lambda b: re.findall(r"^def (\w+)", b, re.M)[-1])
def test_each_code_block_runs_alone(block):
    exec(block, {})  # its own asserts check it


def _compact() -> dict:
    names: dict = {}
    for block in BLOCKS:  # the last one uses the functions of the others
        exec(block, names)
    return names


def test_compact_code_damages_only_the_titles_the_guide_admits():
    to_query = _compact()["to_query"]
    hazards = json.loads((ROOT / "tests/data/hazards.json").read_text("utf-8"))
    damaged = {t for t in hazards["en"] if to_query(t) != normalize(t)}
    assert damaged == {
        "Hello! magazine subscription renewal",
        "Hello, Dolly! soundtrack",
        "Hey, Soul Sister ukulele chords",
        "Good Morning, Vietnam full cast",
    }
    assert [t for t in hazards["th"] if not only_particles_lost(normalize(t), to_query(t))] == []


def test_compact_code_matches_the_cases_the_guide_counts():
    names = _compact()
    same = 0
    for c in CASES:
        if "glossary" in c:
            got = names["expand"](c["text"], c["glossary"])
        elif c["call"] == "to_document":
            got = names["normalize"](c["text"])
        else:
            got = names["to_query"](c["text"], c.get("history", ()))
        same += got == c["expected"]
    assert f"matches {same} of the {len(CASES)} cases" in GUIDE


def test_context7_config_is_within_its_limits():
    config = json.loads((ROOT / "context7.json").read_text("utf-8"))
    assert len(config["description"]) <= 500
    assert [r for r in config["rules"] if len(r) > 255] == []
