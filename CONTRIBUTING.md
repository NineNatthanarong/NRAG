# Contributing to NRAG

Thanks for your interest. Small, focused PRs are the easiest to review and merge.

## Development setup

```bash
git clone https://github.com/NineNatthanarong/NRAG
cd NRAG
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # pytest, ruff, mypy
pip install -e ".[bench]"        # only to run benchmarks/ (numpy, huggingface_hub, httpx)
```

## Running tests

```bash
pytest -q
```

The whole suite is deterministic and offline. Benchmark tests skip themselves when the `bench` extra is not installed.

## Style & checks

```bash
ruff check nrag tests
mypy nrag --ignore-missing-imports
```

CI runs lint on every PR. Type checking is a non-blocking baseline; new code should be typed.

## What makes a good PR

- A failing test first, for bug fixes and new rules.
- A rule must not remove words that can be the question itself. Add the risky inputs to `tests/test_hazards.py` (or `tests/data/hazards.json`). A harm is worse than a miss.
- Never tune the word lists in `nrag/lexicon.py` by reading the benchmark noise generator (`benchmarks/noiser.py`). `tests/test_glossary.py` caps how many of its templates the cleaner may remove, so the benchmark keeps measuring general rules.
- Keep `to_query()` fast. `benchmarks/perf_bench.py` must stay at p50 ≤ 50 µs.
- Benchmark claims need a checked-in, runnable script and a stated model, dataset and seed.
- The package has no runtime dependencies. `tests/test_release_hygiene.py` enforces it.

## Reporting bugs

Open a GitHub issue with the input message, the output you got and the output you expected. For security issues, see [SECURITY.md](SECURITY.md). Please do not open public issues for vulnerabilities.
