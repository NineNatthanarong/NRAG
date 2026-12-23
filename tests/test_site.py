"""The docs site (site/, hosted on Docs7) must match the library and itself."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import nrag

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
CONFIG = json.loads((SITE / "docs.json").read_text("utf-8"))
PAGES = {p.stem: p.read_text("utf-8") for p in SITE.glob("*.mdx")}


def test_navigation_lists_every_page():
    listed = [page for group in CONFIG["navigation"]["groups"] for page in group["pages"]]
    assert sorted(listed) == sorted(PAGES)


def test_internal_links_and_headings_exist():
    for name, text in PAGES.items():
        for page, anchor in re.findall(r'(?:\]\(|href=")/([\w-]+)(?:#([\w-]+))?[)"]', text):
            assert page in PAGES, (name, page)
            headings = re.findall(r"^#+ (.+)$", PAGES[page], re.M)
            slugs = {re.sub(r"[^\w-]", "", h.lower().replace(" ", "-")) for h in headings}
            assert not anchor or anchor in slugs, (name, page, anchor)


def test_agent_prompt_is_the_same_in_the_menu_and_on_the_page():
    assert f"\n{CONFIG['agentSetup'][0]['copy']}\n```" in PAGES["adapt"]


def test_typed_and_searched_tables_are_what_the_library_returns():
    """The struck-out words are part of what was typed; a note in brackets after code is not."""
    rows = []
    for text in PAGES.values():
        for table in re.findall(r"^\| Typed \| Searched \|\n.*\n((?:\|.*\n)+)", text, re.M):
            for row in table.splitlines():
                typed, searched = (cell.strip() for cell in row.strip("|").split(" | "))
                code = re.match(r"`(.+?)`", typed)
                typed = code.group(1) if code else typed
                rows.append((typed if code else typed.replace("~~", ""), searched.strip("`")))
                if not code:  # what is left when the struck words go is what is searched
                    kept = re.sub(r"~~.*?~~", "", typed)
                    assert " ".join(kept.split()) == searched
    assert rows
    assert [(t, s) for t, s in rows if nrag.to_query(t) != s] == []


@pytest.mark.parametrize("page", sorted(PAGES))
def test_python_examples_give_the_commented_result(page):
    for block in re.findall(r"```python\n(.*?)```", PAGES[page], re.S):
        if "\n# '" in block:
            code, expected = block.rsplit("\n# ", 1)
            *setup, call = re.split(r"\n(?=\S)(?!\))", code)
            scope = {"to_query": nrag.to_query}
            exec("\n".join(setup), scope)
            assert repr(eval(call, scope)) == expected.strip()


def test_method_code_runs_and_is_the_code_in_the_guide():
    guide = (ROOT / "ADAPT.md").read_text("utf-8")
    names: dict = {}
    for block in re.findall(r"```python\n(.*?)```", PAGES["code"], re.S):
        exec(block, names)  # its own asserts check it
        assert "# NRAG method, compact form" not in guide or block in guide
    assert "to_query" in names


def test_how_to_examples_run():
    """Those that need another package are only compiled here."""
    names: dict = {}
    for block in re.findall(r"```python\n(.*?)```", PAGES["code"], re.S):
        exec(block, names)  # "Turn a rule off" builds on the copied functions
    ran = 0
    for block in re.findall(r"```python\n(.*?)```", PAGES["how-to"], re.S):
        code = compile(block, "how-to", "exec")
        if not re.search(r"^from (?:openai|langchain_core|llama_index|fastapi)\b", block, re.M):
            exec(code, dict(names))
            ran += 1
    assert ran == 8


def test_api_page_describes_this_version():
    assert f"describes NRAG {nrag.__version__}." in PAGES["api"]
