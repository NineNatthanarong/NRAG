# NRAG v0.2 — Query cleaning for RAG, in a few lines

Status: draft for approval · 2026-12-09 · branch `remodel`

## Calls made during design, not yet confirmed by the owner

These are proposals. Each one can be overruled.

- Languages: **Thai + English**. The owner was asked and did not answer, so this is a design-time default.
- The rule set in §5, rules 1–5, and every word list inside those rules.
- The API shape in §4: `clean()`, `Cleaner`, `clean_document()`.
- The resource budget in §6 (≤ 50 µs per message, wheel ≤ 100 KB). These are **targets, not promises**.
- The Phase 0 proof gate and the pivot thresholds in §7.
- Deleting `research/STRATEGY.md` and the old benchmark files. They stay reachable through git history and tag `v0.1.4`.

## 1. Intent and why

NRAG has no clear direction today: it is half library, half external tool (CLI, server, portable bundles). The owner wants a **library**, and only a library.

The library is for people who already run a RAG system: user message → embedding → semantic search. That pipeline is already enough work. They should not have to add a feature, a connector, a model or a service. NRAG has to make their retrieval **measurably better** by adding **a few lines of code**.

```python
from nrag import clean

q = clean(user_message, history=chat_history)   # str -> str
hits = vector_db.search(embed(q))               # their existing code, unchanged
```

## 2. Decisions the owner made

- Library, not an external tool.
- **No LLM.** Everything is rule-based, local and deterministic.
- **Resources:** using NRAG costs no more than ordinary text processing. No extra CPU or RAM worth thinking about, and no storage at all.
- **In-place rewrite:** same repo, same PyPI name `nrag`, released as **v0.2.0**. Old code is deleted; `v0.1.4` (the tag exists) is the fallback for current users (`pip install "nrag<0.2"`).

## 3. Goals, non-goals, anti-goals

**Goals**
- Turn a raw chat message into a cleaner query string for any embedder or retriever.
- Work against the user's **existing, unchanged index**. Nobody has to re-embed their corpus.
- Zero runtime dependencies (stdlib only), no files written, no models, no state between calls.
- Show a measured retrieval gain on noisy, chat-style queries with real embedders (§7).

**Non-goals**
- No LLM, no embeddings, no search engine, no vector DB, no reranking.
- No dictionary-based spell correction and no Thai word-segmentation library (pythainlp and similar). Both need megabytes of data.
- No CLI, no server, no export bundles, no LangChain/LlamaIndex adapters. Plain functions are already drop-in.

**Anti-goals: these count as failure even if everything else works**
- **Making a clean query worse.** `clean(q)` on an already-clean query must score the same as `q` (§7).
- Returning an empty string. If cleaning removes everything, return the normalized input.
- Deleting the subject of the question. This includes the URL, code, ID or error code the user is asking about.
- Adding a runtime dependency, a data file, or any disk writes.
- Requiring the user to re-embed their documents.

## 4. API

```python
from nrag import clean, Cleaner, clean_document

clean(text: str, *, history: list[str] | None = None,
      glossary: dict[str, str] | None = None) -> str

c = Cleaner(glossary={"กยศ": "กองทุนเงินให้กู้ยืมเพื่อการศึกษา", "SLA": "service level agreement"})
c(text, history=None) -> str          # compiles the glossary once; reuse across calls

clean_document(text: str) -> str      # OPTIONAL; normalization only (rule 1)
```

- `clean()` is a thin wrapper around a module-level default `Cleaner`.
- `history` is the list of **previous user turns**, oldest first. Only rule 5 uses it.
- Language is detected per span by Unicode script; there is no `lang` parameter. Mixed Thai and English is the normal case.
- `clean_document()` exists for users who **choose** to re-embed. It applies rule 1 only: no filler or particle stripping, no glossary. The query side must never depend on it.

## 5. The rules

They run in this order. Every rule is a precompiled module-level regex or a dict lookup.

**Rule 1: Normalize**
- Unicode NFKC, then remove zero-width and control characters.
- Thai digits ๐–๙ → 0–9.
- Fix duplicated Thai vowel and tone marks; compose the split sara am (ํ + า → ำ).
- Collapse repeated **letters only**: a run of 3 or more → 1 for Thai. For Latin, a run of 4 or more (or of 3 on a vowel or at the end of a word) → 1, or → 2 where that spells a common English word with a double letter ("มากกกก" → "มาก", "pleeease" → "please", "goooood" → "good"). Never touch digits, IDs, codes or Roman numerals ("1000", "A111", "ERR-0001", "xviii"). Legitimate doubles and triples stay ("รร", "good", "book", "Schifffahrt").
- Collapse whitespace.

**Rule 2: Strip markup noise**
- Remove emoji, HTML tags and markdown emphasis or heading markers (`**`, `__`, leading `#`, backticks).
- **Keep URLs and the contents of inline code as they are.** They are often the subject of the question.

**Rule 3: Strip chat filler**
- **Leading** greetings and preambles. Thai: "สวัสดีครับ/ค่ะ", "รบกวนสอบถาม(หน่อย)", "ขอถามหน่อย". English: "hi", "hello", "hey", "quick question", "can you tell me".
- **Trailing** thanks: "ขอบคุณครับ", "thanks", "thank you"; in English also a request or sign-off after the question's punctuation ("? help pls", ". Please advise", "? tia"), never one that is the question ("What does lmk mean").
- Thai polite particles (ครับ, ค่ะ, คะ, นะคะ, นะครับ, จ้า, จ้ะ, ฮะ) are removed **only at the end of the message or immediately before punctuation or whitespace that ends a clause**. They are never removed mid-string: "คะ" in "คะแนน" and "นะ" in "ชนะ" must survive.
- Word lists are module-level tuples. The builder curates them; they are not configurable in v0.2.

**Rule 4: Glossary (only when the user passes one)**
- **Append** the full form and keep the abbreviation, because documents may use either: "กยศ กู้ได้กี่บาท" → "กยศ (กองทุนเงินให้กู้ยืมเพื่อการศึกษา) กู้ได้กี่บาท".
- Latin terms match whole tokens, case-insensitively. Thai terms match as substrings, longest key first, because Thai has no spaces.
- Compile one alternation regex per `Cleaner`.

**Rule 5: History carry-over (only when `history` is passed)**
- Trigger, Thai: the cleaned message is short (≤ 15 Thai characters) **or** it contains a reference marker (อันนั้น, อันนี้, ตัวนั้น, แล้ว…ล่ะ).
- Trigger, English (changed 2026-12-10 on measurement, see the ledger): a reference marker ("that one", "what about", "and …?") in ≤ 12 words, **or** a pronoun (it, they, this, that, …; "there" as a place) in ≤ 8 words, **or** ≤ 4 function words only ("how much?"). A short English message with a word of its own ("refund policy?") does not carry: on TopiOCQA this beats the length rule on BM25, TF-IDF and six embedders, and with unrelated history it cuts the harm from −0.069 to −0.0004 nDCG@10 (nfcorpus).
- When triggered, prepend the cleaned **last** user turn: `"<last turn> <current>"`.
- This is the riskiest rule because the topic may have changed. Its benchmark is separate (§7), and it is dropped if it does not pay off.

## 6. Resource budget (targets)

- Runtime dependencies: `[]`. Benchmark dependencies live in a `bench` extra; test dependencies live in `dev`.
- Speed: p50 ≤ 50 µs per ~200-character message on a laptop, measured by `benchmarks/perf_bench.py`.
- Wheel ≤ 100 KB. No data files. Import time stays small: no work at import time beyond compiling the regexes.
- `clean()` is a pure function: the same input always gives the same output.

## 7. Proof (Phase 0 gates the deletion of old code)

The question is whether rule-based cleaning helps **modern embedders**. Measure it before deleting anything.

**Phase 0: does noise hurt? (needs no cleaner code)**
- Datasets: BEIR scifact, nfcorpus and fiqa, which are English; **MIRACL-th** for Thai.
- Embedders: `text-embedding-3-small` and `qwen3-embedding-4b` via OpenRouter.
- Arms: `raw` vs `noisy`.
- The noiser is written **independently of the cleaner's rules**. It draws from its own template list of chat greetings, particles, emoji and elongations, so the test is not "the cleaner undoes my own noiser". Use real chat-style queries wherever a dataset has them.
- **Noise density (design-time default; the owner has no real chat data):**
  - Rather than betting on one arbitrary setting, report three levels. The pivot and ship gates are judged at **medium**.
  - **light:** 50% of queries get exactly one element, either a leading greeting or a trailing particle/thanks.
  - **medium:** every query gets noise.
    - Leading greeting or preamble: 60% of queries.
    - Trailing particle (Thai) or thanks (English): 70%.
    - One emoji: 30%.
    - One elongated letter: 30%.
  - **heavy:** every element above on 100% of queries, plus two elongated letters.
  - Fixed random seed. The noiser's template lists are written separately from the cleaner's word lists, and at least half of the templates must not appear in the cleaner's lists. This measures generalization, not memorization.
- **Pivot criterion:** if `noisy` is within 0.01 nDCG@10 of `raw` on both embedders, there is little for cleaning to recover. Stop and return to the owner before building rules 1–3. A glossary-only direction, or reconsidering the no-LLM decision, would be on the table.

**Phase 2: does cleaning help? (after rules exist)**
- Arms: `raw`, `noisy`, `clean(noisy)`, `clean(raw)`.
- **How results are judged (design-time default):**
  - Every gate is checked per cell, where a cell is one dataset × one embedder. Scores are never averaged across cells.
  - The pivot fires only when **every** cell shows a gap below 0.01.
  - Cells whose gap is below 0.01 are left out of the 50% recovery rule, because that much difference is within run-to-run noise.
  - If only the Thai cells show a real gap, go back to the owner, since scope may change.
- **If Phase 2 misses the bar (design-time default):** stop and go back to the owner. The old code stays intact. Deletion (step 3) happens only once Phase 2 passes.
- Ship criteria:
  - `clean(noisy)` recovers at least 50% of the `raw`→`noisy` gap.
  - **`clean(raw)` ≥ `raw` − 0.002** on every dataset × embedder (the "never worse" anti-goal).
- Rule 5 is measured separately on a conversational set (QReCC or TopiOCQA): with `history` vs without.
  - **Design-time default:** the full corpora are tens of millions of passages, too costly to embed. Use a subsampled corpus: every relevant passage plus about 20k random distractors. This flatters the absolute scores but still shows the difference between with- and without-`history`.
  - The evidence is English only. If rule 5 does not improve results here, it is dropped from v0.2.
- The glossary is covered by unit tests only, because there is no public benchmark for it.

**Running the benchmark**
- It needs `OPENROUTER_API_KEY`, which is not set in this environment, plus a small embedding spend. `.bench_cache/` does not exist yet. Ask the owner before running.
- The harness reuses the embedding and cache code from `benchmarks/dense_bench.py`. The new harness carries its own BEIR loader and IR metrics (moved from `nrag/eval/ir_metrics.py`). It does not import the library internals, which are being deleted.

## 8. What the in-place rewrite touches

**Delete**
- `nrag/`: `engine/`, `augment/`, `retrieve/`, `llm/`, `generate/`, `ingest/`, `integrations/`, `store/`, `tokenize/`, `eval/`, plus `app.py`, `cli.py`, `config.py`, `portable.py`, `service.py`, `tco.py`, `results.py` and `_types.py`.
- `benchmarks/`: everything except the reusable parts of `dense_bench.py` and `plot_dense.py`.
- `examples/demo.py` and `research/STRATEGY.md`.
- All of `tests/`.
- Old images in `assets/` (`perf-scifact.*`, `tco.*`, `dense-bench.svg`). The banner stays until the owner replaces it.
- `idx_csc/` (a v0.1 index) is gitignored; untracked in the 0.2.0 release.

**Create**
- `nrag/__init__.py` exporting `clean`, `Cleaner`, `clean_document` and `__version__ = "0.2.0"`. Keep `py.typed`.
- One or two modules holding the rules and word lists. The builder chooses the layout.
- `tests/`:
  - One test per rule.
  - Hazard cases: คะแนน, ชนะ, 1000, ERR-0001, a URL subject, รร, good.
  - Never-empty output.
  - Determinism.
  - `clean_document` applies only rule 1.
  - Updated release-hygiene test: the version matches and `dependencies == []`.
- `benchmarks/clean_bench.py` for Phase 0 and Phase 2, and `benchmarks/perf_bench.py`.
- `examples/quickstart.py`.

**Update**
- `pyproject.toml`:
  - `dependencies = []`; remove `[project.scripts]`.
  - Extras become `dev` and `bench` only.
  - New description and keywords; remove "embedding-free" and "tantivy".
- `README.md`: rewrite around the three-line example and the §7 results. Only publish numbers that were actually measured.
- `CHANGELOG.md`: a 0.2.0 breaking-change note with the `nrag<0.2` pin.
- `CITATION.cff` and `CONTRIBUTING.md`.
- `.github/workflows/ci.yml`: drop the extras step and change the smoke test to call `clean()` instead of `Nrag(...)`.
- Regenerate `uv.lock`.
- `python-publish.yml` likely needs no change.

## 9. Order of work

0. **Phase 0 benchmark** (§7). Stop if the pivot criterion fires.
1. Build `nrag.clean`: rules 1–4 with tests, then rule 5.
2. Phase 2 benchmark and perf benchmark. Drop any rule that breaks "never worse".
3. Delete the old code and update the packaging, docs and CI (§8).
4. Release v0.2.0. Publishing happens only when the owner says so.

## 10. Approaches considered

1. **In-place rewrite, v0.2.0 (chosen).** One identity, the name is kept, and the breaking change is handled by the `nrag<0.2` pin.
2. New core plus old code as an `nrag[legacy]` extra. Rejected: it keeps two identities, which is the problem being fixed, and leaves 5k lines to maintain.
3. New package name, archive NRAG. Rejected: it loses the name and its history for no gain.

The LLM question was also settled: **rule-based only** (chosen) over LLM-required or tiered rules plus optional LLM. This was the owner's call.

## 11. Left to the builder

- Exact word lists and regex patterns.
- The rule 5 threshold.
- Module layout inside `nrag/`.
- Noiser templates, kept independent of the rule lists.
- Which MIRACL-th split to use.
- Benchmark output format.
