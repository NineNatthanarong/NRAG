"""Release hygiene: one version, no runtime dependencies, a three-name API."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import nrag

ROOT = Path(__file__).resolve().parents[1]


def test_version():
    assert nrag.__version__ == "0.5.0"


def test_no_runtime_dependencies():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    with open(ROOT / "pyproject.toml", "rb") as fh:
        project = tomllib.load(fh)["project"]
    assert project["dependencies"] == []
    assert "scripts" not in project


def test_public_api_is_the_cleaner_only():
    assert set(nrag.__all__) == {"to_query", "Cleaner", "to_document", "__version__"}
    for name in nrag.__all__:
        assert hasattr(nrag, name), name


@pytest.mark.parametrize("module", ["nrag", "nrag.retrieve"])
def test_import_pulls_in_the_standard_library_only(module):
    # -S: no site, so no .pth hooks; the source tree is found through the working directory.
    out = subprocess.run(
        [sys.executable, "-S", "-X", "importtime", "-c", f"import {module}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    names = {
        line.rsplit("|", 1)[1].strip().split(".")[0]
        for line in out.splitlines()
        if line.startswith("import time:") and "|" in line and "imported package" not in line
    }
    assert "nrag" in names
    foreign = sorted(n for n in names if n != "nrag" and n not in sys.stdlib_module_names)
    assert foreign == []
