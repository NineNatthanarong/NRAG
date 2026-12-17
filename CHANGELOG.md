# Changelog

All notable changes to NRAG are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/)
(pre-1.0: minor versions may break APIs).

## [Unreleased]

### Added

- `nrag.retrieve.Index`: an in-memory BM25 index searched with `to_query()`, no model and
  no dependencies. `add(docs, ids, titles=None)`, `search(query, k=10, history=None)` ->
  `[(id, score)]`. English: Snowball-stemmed words, character 4-grams and RM3 feedback fused
  by reciprocal rank; Thai: words (with the optional `nrag[thai]` extra) and bigrams with a
  title boost. Vendors the Snowball English stemmer (BSD-3-Clause) in `nrag/_snowball.py`.

## [0.3.0] — 2026-12-16

**Breaking.** Two functions are renamed. They take the same arguments and return the same
output as in 0.2.1. There are no aliases for the old names.

### Changed

- `clean()` is now `to_query()`: replace `from nrag import clean` with
  `from nrag import to_query`. The new name says what the function returns, a search query,
  rather than only what it removes.
- `clean_document()` is now `to_document()`. The benchmark's `--doc-proc clean_document`
  option is now `--doc-proc to_document`.
- **Rule 5 (history):** a follow-up is now led by the conversation's first message that has
  content, then the latest one: `"and for students?"` after `"Do you ship to Japan?"` and
  `"How much is the premium plan?"` gives `"Do you ship to Japan? How much is the premium plan?
  and for students?"`. The first message is read from the whole history, not only the last
  three. English follow-ups are also spotted by *else*, *other*, *another*, *besides* or *also*
  (up to 12 words) and by *the* in a lower-case message of up to 8 words. On TopiOCQA the gain
  from `history` goes from +0.03–0.06 to +0.11–0.13 nDCG@10 across the 8 retrievers; a new
  question sent with unrelated history loses up to 0.013 (fiqa, MIRACL-th).
- **Stretched letters:** in a query, a Latin letter repeated four or more times that rule 1
  keeps goes to one letter (`aaaaand` → `and`, `high-faaaaat` → `high-fat`, `PLEEEEASE` →
  `PLEASE`), except in a word that is only the run (`yyyy`), `#`/`@` tags and URLs. Documents
  are unchanged. With heavy noise, `to_query()` now wins back 75–88% of the loss on the English
  datasets (60–69% in 0.2.1).

The comparison with hand-written cleaning that led to both changes, on BM25, TF-IDF and six
embedders, is in `docs/diy-vs-nrag.md`.

## [0.2.1] — 2026-12-10

Documentation only. `clean()`, `Cleaner` and `clean_document` behave exactly as in 0.2.0.

### Fixed

- The README's link to the full benchmark report works again: the report is now
  `docs/benchmark-report.md`. The 0.2.0 page on PyPI points to a path that no longer exists.
- The README now states the rules' limits that 0.2.0 already had: how follow-ups are
  detected (`history` can attach the earlier message to a short new question or a bare
  "ok"), the 200-character cut, inline code, English thanks after a comma, capitals,
  `#` headings, and case-insensitive glossary keys.

## [0.2.0] — 2026-12-10

**Breaking.** NRAG is now a rule-based cleaner for chat messages, applied before they are
embedded or searched. The 0.1 embedding-free RAG engine is removed. To keep it, pin
`pip install "nrag<0.2"`.

### Added

- `clean(text, *, history=None, glossary=None) -> str`: five deterministic rules.
  - Normalize Unicode, hidden characters, full-width text and stretched letters.
  - Strip emoji and markup.
  - Strip greetings, thanks, sign-offs and Thai polite particles at the edges.
  - Expand a glossary.
  - Carry the previous message into a follow-up question.
- `Cleaner(glossary=...)`: the same rules, with the glossary compiled once.
- `clean_document(text)`: rule 1 only, for documents before they are embedded, per chunk.
- `benchmarks/`: the measurement harness (`clean_bench.py`, `variant_bench.py`,
  `perf_bench.py`, `heldout_check.py`, an independent chat-noise generator and a
  document-noise generator). It is not part of the installed package. Measured on 8 retrievers
  and 4 datasets with paired-bootstrap CIs, nDCG@10:
  - At heavy noise, `clean()` recovers 53–97% of the loss.
  - On clean queries it stays within ±0.0007.
  - `history` adds 17–23% on TopiOCQA.
  - Full report: `docs/benchmark-report.md`.

### Removed

- The `Nrag` facade and everything behind it:
  - engines (Tantivy, SQLite FTS5, bm25s, in-memory BM25);
  - LLM compilation and query expansion;
  - fusion and routing;
  - chunking and loaders;
  - the metadata store;
  - portable bundles;
  - the HTTP service;
  - the TCO model;
  - LangChain and LlamaIndex adapters;
  - BEIR and BRIGHT runners.
- The `nrag` command-line tool.
- Runtime dependencies: `tantivy`, `snowballstemmer`, `httpx`. The package now has none.
- Extras `openai`, `bm25s`, `pdf`, `tiktoken`, `eval`. New extras are `dev` and `bench`
  (benchmarks only).

## [0.1.4] — 2026-08-08

Retrieval-quality release: the lexical core was benchmarked on four BEIR datasets and
re-tuned. **nDCG@10 improves on every dataset×engine tested, up to +0.066, at $0 query
cost.** Full grids and reproduction commands: `benchmarks/lexical_tuning_v014.md`.

### Changed (affects ranking — re-run your own evals if you tuned weights)

- **Default field weights**: `ngram 0.6 → 0.3`, `title 2.5 → 0.5`. The old title boost
  was the single largest source of lost precision on all four benchmarked datasets
  (SciFact +0.021, NFCorpus +0.011, FiQA +0.008, ArguAna +0.004 nDCG@10 vs old defaults).
- **Single-field engines (SQLite/bm25s path) now honor `FieldWeights`**: legs are fused
  by weighted convex combination (min-max normalized) instead of unweighted RRF, matching
  Tantivy's semantics. SciFact/sqlite: **0.6304 → 0.6965 (+0.066)**. `fusion="rrf"` remains
  available; `rrf_k` default 60 → 10 (low k won every RRF sweep). Zero-weight legs are
  skipped entirely.
- The two-leg CSC fusion is decoupled from the engine fusion default via `csc_fusion`
  (stays `"rrf"`, the setting the compiled-preset results were validated with).

### Added

- **`Nrag.search_docs(query, k, agg="max"|"sum")`** — document-level retrieval (one hit
  per source document, aggregated over its chunks).
- **Tunable BM25 parameters**: `Nrag(bm25_k1=..., bm25_b=...)`, honored by the bm25s
  engine (tantivy/SQLite ship fixed upstream parameters and document that).
- **Dependency-free BEIR evaluation**: `nrag.eval.load_beir` falls back to a
  standard-library loader when the `beir` package is absent — quality evals now run on
  the core install.
- **Checked-in, reproducible benchmark harness** (`benchmarks/lexical_grid.py`) with
  per-run provenance logging (`benchmarks/grid_results.jsonl`) — replaces the
  previously-referenced `scratch/` scripts.

## [0.1.3] — unreleased

### Fixed

- **Metadata filters are now enforced on every engine.** Tantivy and SQLite only push down
  `doc_id`/`section` clauses; filters on arbitrary metadata keys or `mtime_after` were
  silently ignored and returned unfiltered results. Engines now declare exactly what they
  cover (`prefilter_covers`) and the retrieve layer post-filters the rest. If you relied on
  metadata filters for tenancy or permissions, upgrade immediately.
- **`compile_reasoning=False` now actually disables the reasoning/inferences section** of the
  compiler (it was a no-op due to a wrong config attribute lookup) and participates in the
  compile cache key.
- **Version is single-sourced.** The index manifest and `nrag serve` reported `0.1.0`
  regardless of the installed version; both now derive from `nrag.__version__`, and the CLI
  gained `nrag --version`.
- `Config.from_preset()` raises `ValueError` for unknown presets instead of silently
  falling back to `quality`.

### Changed

- Removed the unused `html` extra (`selectolax` was declared but never imported; the HTML
  loader uses the standard library). `pip install nrag[html]` should be dropped from install
  commands.
- The RAGAS runner's install hint now points at the real extra: `pip install "nrag[eval]"`.

### Added

- CI: test matrix (Python 3.10–3.13, Linux/macOS/Windows), ruff lint, mypy baseline,
  wheel/sdist build + clean-venv install smoke test. Publishing now runs the test suite first.
- `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`, this changelog.

## [0.1.2] — 2026-07-01

Initial public release line: compiler + CSC consensus weighting, two-leg sparse fusion,
adaptive router, portable bundles, hosted compile service, TCO model, LangChain/LlamaIndex
adapters, BEIR/BRIGHT runners.
