# Changelog

All notable changes to NRAG are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/)
(pre-1.0: minor versions may break APIs).

## [0.5.0] — 2026-12-24

Better Thai search in `nrag.retrieve`, optional matching of English misspellings and word families,
and fixes to the glossary, clothing sizes and the Thai history rule. No name or argument was removed;
search results for Thai messages change.

### Added

- `ADAPT.md`: how a coding agent brings NRAG's rules into another project without installing the
  package, with a prompt to paste in the README and language-neutral cases in
  `tests/data/adapt_cases.json`. `AGENTS.md` points agents to it.
- `ADAPT.md` opens with the method as short standalone code blocks, measured by
  `benchmarks/compact.py`. The README and `context7.json` present the method first and the library
  second.
- README: a text heading and a "use when / skip when" table.
- `site/how-to.mdx`: integrations (Qdrant, LangChain, LlamaIndex, FastAPI), testing on your own
  data, finding the rule that removed a word, upgrading, and what the package can't do.
  `tests/test_site.py` runs its examples.
- `Index(variants=True)`, English only and off by default: a word also matches its word family at a
  fifth of a match, and a word no document has matches the words one slip away. With one
  misspelled word per query, nDCG@10 rises by 0.010 (not significant), 0.046 and 0.023 on scifact,
  nfcorpus and fiqa.
- `Index(synonyms=...)`, Thai only: your own table of words that may stand for each other. No table
  is shipped.
- Benchmarks: two sets of real Thai posts (`th-forum`, `th-health`), English-only embedders on
  Thai, a one-typo arm, a comparison with 0.4.0, counts of queries that got worse, and peak memory.

### Fixed

- The code to copy in `ADAPT.md` and on the site: a message with an apostrophe ("what's") or the
  word เขียน kept its greeting and thanks, and common words such as "cofffffee" and "accccount"
  lost a letter of their double. The package was not affected.
- `to_query()` keeps a clothing size with four or more x ("xxxxl", "XXXXL"), as `to_document()`
  does. It searched for "xl".
- A glossary key that is also an everyday English word (IT, US, OR, WHO) no longer expands that
  word: "can you fix it" stays as it is. Such a key now has to be typed in capitals, except in a
  message with Thai in it ("ฝ่าย it").

### Changed

- `history`: a Thai message of up to 15 characters no longer gets the earlier messages just for being
  short. It does when it names nothing to search for ("ราคาเท่าไหร่"), ends in ล่ะ ("สีดำล่ะ"), holds a
  reference word or only acknowledges. On 245 short posts that stand alone, one unrelated earlier
  message had taken BM25 nDCG@10 from 0.088 to 0.003 (`docs/short-thai-history-plan.md`). A short
  answer such as "สีดำ" is now searched alone.
- Package description, keywords, classifiers and links say what NRAG does more plainly.
- Thai search in `Index`: long messages rely less on character bigrams, titles match with or without
  a class noun or in another spelling, and "how many" and "how tall" questions look for a number with
  the right classifier or unit. nDCG@10 against 0.4.0: +0.143 and +0.030 on two sets of real Thai posts, MIRACL-th +0.004
  (interval includes zero). English rankings are the same as in 0.4.0.
- Results in the README and on the site were measured again. The cleaning scores did not move. The
  gain from `history` is now reported on the 2,309 turns that have an earlier question
  (+59% to +119%) as well as on all 2,514 (+44% to +77%), with intervals over whole conversations.
  On conversations the rule was not developed on (MTRAG, BM25) the gain is +0.018 and its interval
  includes zero.

## [0.4.0] — 2026-12-17

Search without an embedder: `nrag.retrieve` ranks your chunks by BM25 with the message cleaned
by `to_query()`. No model and no dependencies; Thai words with the optional `nrag[thai]` extra.
`to_query()`, `to_document()` and `Cleaner` are unchanged.

### Added

- `nrag.retrieve.Index(k1=None, b=0.75, fusion=True)`, an in-memory index:
  `add(docs, ids, titles=None, lead=None)` and
  `search(query, k=10, history=None, lead_prior=0.0)` -> `[(id, score)]`, best first.
  - A query without Thai is ranked by reciprocal-rank fusion of three BM25 runs:
    Snowball-stemmed words re-scored by score regularisation, character 4-grams, and RM3
    feedback. `fusion=False` ranks by one plain BM25 run over stemmed words instead.
  - A query with Thai is ranked by BM25 over Thai words and character bigrams, with question
    words left out and a title boost. When documents have titles, the first 100 are re-ranked:
    up when the title is in the query as whole words, and up when the document holds the kind
    of answer asked (a date for "when", a number for "how many"). `lead` and `lead_prior` lift
    the first passage of an article; they are off by default.
  - Vendors the Snowball English stemmer (BSD-3-Clause) in `nrag/_snowball.py`.
- `nrag.retrieve.Session(index)`: one conversation. `search(message, k=10)` passes the earlier
  messages as `history` and, on a follow-up, adds the title of the previous answer's best
  document. `reset()` starts a new conversation.
- The `thai` extra: `pip install "nrag[thai]"` installs pythainlp for Thai words.

### Measured

nDCG@10 on test splits (TopiOCQA: dev); every setting was picked on train or tuning splits.
Every number here comes from `benchmarks/retrieve_bench.py`; the embedder scores it compares
against come from a `clean_bench.py` phase-2 run.
- `Index()`: scifact 0.691, nfcorpus 0.337, fiqa 0.255, MIRACL-th 0.691 (the benchmark's
  57k-passage sample). It beats BM25 on plain words on all four, by +0.023 to +0.144.
- On the full MIRACL-th corpus (542,166 passages) the Thai rules raise `Index()` from 0.510 to
  0.585, +0.074 [+0.060, +0.090]. With `lead_prior=0.1` it reaches 0.611. The rule ideas came
  from earlier looks at test results, so read this gain as somewhat optimistic. One fix came
  after the test splits were scored ("how many" no longer fires on `กี่` inside `เกี่ยว`); it
  changed 4 queries.
- Against embedders:
  - scifact: it beats all-MiniLM-L6-v2 and bge-m3 (+0.046, +0.047) and ties
    multilingual-e5-large.
  - nfcorpus: it beats bge-m3 and ties all-MiniLM-L6-v2 and multilingual-e5-large.
  - On both, bge-base-en-v1.5, text-embedding-3-small and Qwen3-Embedding-4B beat it.
  - fiqa: every embedder beats it, by 0.11 to 0.34.
  - MIRACL-th: it beats text-embedding-3-small by +0.092 and trails multilingual-e5-large,
    bge-m3 and Qwen3-Embedding-4B by 0.18 to 0.19.
- `Index(fusion=False)` searches English queries about 10 to 25 times faster and holds a
  third to half the memory. It costs 0.009 on scifact, 0.018 on nfcorpus and 0.006 on fiqa
  on the original queries (only nfcorpus significant), and 0.017, 0.041 and 0.011 under heavy
  chat noise (all significant). Thai queries rank and search the same either way.
- `Session` against `Index.search(message, history=...)` on TopiOCQA dev (2,514 turns):
  0.310 vs 0.283, +0.027 [+0.018, +0.035], with conversations resampled. This was measured on
  English only, on turns the history rule was designed on, so read it as somewhat optimistic.
- Without pythainlp, MIRACL-th scores 0.652 (−0.038).

### Known limits

- Any Thai character sends a query down the Thai path. A mixed query such as `ราคา iphnoe`
  then loses the fusion and its typo rescue.
- A new question sent with unrelated history loses 0.007 nDCG@10 on MIRACL-th, with
  `Session` [−0.012, −0.002] or with `history` [−0.013, −0.002]. This comes from
  `to_query()`'s history rule (0.3.0).
- A Thai title with `.` or `?` in it, such as `ป.ป.ช.`, never matches the title rule.
- Every `add()` checks each document for digits and dates, which only Thai queries use. This
  makes building an English index slower: about 15%, a third with `fusion=False` (measured
  once, not by `retrieve_bench.py`).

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
