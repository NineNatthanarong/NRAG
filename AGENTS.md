# NRAG for agents

NRAG is a rule-based chat-message cleaner for RAG and search: English and Thai, no model, no dependencies.

- **Using its methods in another project without installing it:** follow [ADAPT.md](ADAPT.md).
- **Calling it as a library:** see "API" in [README.md](README.md).
- **Changing this repository:** read [CONTRIBUTING.md](CONTRIBUTING.md) first, then the rules below.

## Changing this repository

- `nrag/` stays rule-based and standard library only: no model and no network call. Models belong in `benchmarks/`.
- Check with `python -m pytest -q`, `ruff check nrag tests` and `ruff format --check nrag tests`.
- When a rule changes, update what describes it: README "What it does", the rule map in `ADAPT.md` and the expected values in `tests/data/adapt_cases.json`. `tests/test_adapt.py` fails on stale cases and names.
- A new benchmark number needs a checked-in script and a stated model, dataset and seed. Keep its caveats next to it.
