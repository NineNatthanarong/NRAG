# NRAG for agents

NRAG is a rule-based method for cleaning chat messages before RAG or keyword search, and a Python library that implements it. English and Thai, no model, no dependencies.

- **Using the method in another project, nothing to install:** [ADAPT.md](ADAPT.md) has it as short code blocks, with steps for adapting them.
- **Calling it as a library:** see "API" in [README.md](README.md).
- **Changing this repository:** read [CONTRIBUTING.md](CONTRIBUTING.md) first, then the rules below.

## Changing this repository

- `nrag/` stays rule-based and standard library only: no model and no network call. Models belong in `benchmarks/`.
- Check with `python -m pytest -q`, `ruff check nrag tests` and `ruff format --check nrag tests`.
- When a rule changes, update what describes it: README "What it does", the rule map in `ADAPT.md` and the expected values in `tests/data/adapt_cases.json`. `tests/test_adapt.py` fails on stale cases, names and code blocks. When a code block in `ADAPT.md` changes, run `benchmarks/compact.py` again and update the results table there.
- A new benchmark number needs a checked-in script and a stated model, dataset and seed. Keep its caveats next to it.
