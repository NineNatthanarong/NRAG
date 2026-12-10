# NRAG v0.2 Query Cleaning: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rewrite NRAG into a zero-dependency, rule-based `clean()` that turns raw chat messages into better queries for any embedder. Prove it helps before the old code is deleted.

**Architecture:**
- The benchmark harness is built first and lives in `benchmarks/`. It must not import the old library.
- The cleaner is a pipeline of five regex/dict rules in `nrag/rules.py`, with its word lists in `nrag/lexicon.py`. `nrag/cleaner.py` exposes `Cleaner`, `clean` and `clean_document`.
- There are two owner checkpoints (Task 4: Phase 0, Task 10: Phase 2). Deletion (Task 11) happens only after both pass.

**Tech Stack:**
- The library is Python ≥ 3.10, stdlib only (`re`, `unicodedata`).
- Benchmarks use `numpy` and `huggingface_hub`, plus the OpenRouter `/embeddings` endpoint.
- Tests use `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-09-nrag-clean-design.md`

## Global Constraints

- Runtime `dependencies = []`. The library imports only the stdlib. No data files, no disk writes, no state between calls.
- Python ≥ 3.10. Package name `nrag`. New version `0.2.0`. `v0.1.4` is the fallback (`pip install "nrag<0.2"`).
- No LLM, no embeddings, no search engine anywhere in `nrag/`.
- Never return an empty string for non-empty input. If cleaning empties the message, return `normalize(text)`.
- Never remove URLs, inline-code contents, IDs or error codes.
- Targets, not promises: p50 ≤ 50 µs per ~200-char message; wheel ≤ 100 KB.
- Embedders: `openai/text-embedding-3-small` and `qwen/qwen3-embedding-4b` via OpenRouter. The key comes from `OPENROUTER_API_KEY` only. Cost cap: $5 per run.
- Gates are judged per cell (one dataset × one embedder) at noise level **medium**:
  - **Pivot:** every cell has `raw − noisy < 0.01` nDCG@10.
  - **Ship:** `clean(noisy)` recovers ≥ 50% of the gap in every cell whose gap is ≥ 0.01, **and** `clean(raw) ≥ raw − 0.002` in every cell.
  - **Thai only:** if only the Thai cells have a gap ≥ 0.01, return to the owner.
- Running any paid benchmark requires the owner's explicit go-ahead.

## Review Focus

1. **Code-mixed messages** ("ขอ API key ใหม่ยังไงครับ"): Thai particles are stripped; the Latin tokens are untouched. Test lives in Task 6.
2. **A message that is entirely filler** ("สวัสดีครับ", "thanks!", "🙏", "Hi!"): when rules 1–3 leave nothing word-like, returns the normalized original, never `""` (only a message that rule 1 empties, such as `""` or whitespace, returns `""`). Filler that rule 3 keeps on purpose stays as a miss, so the result can be partial: "thanks 🙏" → "thanks", "ขอบคุณนะครับ" → "ขอบคุณนะ". Test lives in Task 6 (`test_all_filler_not_empty`).
3. **A pasted 100 KB log or document**: finishes in < 0.5 s, so no regex can backtrack catastrophically. Test lives in Task 9.
4. **Identifiers inside messages** (`www.example.com`, `__init__`, `C#`, `ERR-0001`, `Chapter III`, `1000`): unchanged. Tests live in Tasks 5–6.
5. **Bad input types**: `None` or `bytes` raises `TypeError`; `""` returns `""`. Test lives in Task 5.

---

### Task 1: Benchmark plumbing that does not depend on the old library

**Files:**
- Create: `benchmarks/ir_metrics.py`, a verbatim copy of `nrag/eval/ir_metrics.py`.
- Create: `benchmarks/bench_common.py`.
- Test: `tests/test_ir_metrics.py`. Move the tests from `tests/test_metrics.py`, change the import, and delete the old file.

**Interfaces:**
- Produces in `ir_metrics`: `evaluate_run(qrels, run, metrics) -> dict[str, float]`, `ndcg_at_k`, `recall_at_k`, `reciprocal_rank`. Signatures are unchanged.
- Produces in `bench_common`:
  - `MODELS = [("openai/text-embedding-3-small", "te3-small"), ("qwen/qwen3-embedding-4b", "qwen3-4b")]`
  - `METRICS = ("ndcg@10", "recall@10", "recall@100", "mrr")`
  - `slug`, `cache_dir`, `embed_all`, `dense_run`: move these from `benchmarks/dense_bench.py`, keeping the same signatures. `dense_run` imports `evaluate_run` from `ir_metrics`.
  - `load_beir_stdlib(dataset, data_dir="datasets", split="test") -> (corpus, queries, qrels)`: move from `lexical_grid.py`.
  - `load_miracl_th(data_dir="datasets", n_distractors=50_000, seed=0) -> (corpus, queries, qrels)`. Uses Thai **dev** topics and qrels from HF `miracl/miracl` and the corpus from `miracl/miracl-corpus` (`th`) via `huggingface_hub`. Verify the file paths on first run. The corpus is every judged passage plus `n_distractors` sampled with `random.Random(seed)`.
  - `load_topiocqa(data_dir="datasets", n_corpus=20_000, seed=0) -> (corpus, turns, qrels)`:
    - Source: HF `McGill-NLP/TopiOCQA`, dev split.
    - `turns: dict[qid, tuple[str, list[str]]]` maps each query id to `(question, previous user questions oldest-first)`.
    - Corpus: the gold passages of all dev turns, padded with train gold passages up to `n_corpus`.

- [ ] **Step 1:** Create `tests/test_ir_metrics.py` with the existing metric tests. At the top, add `sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))` and import from `ir_metrics`. Delete `tests/test_metrics.py`.
- [ ] **Step 2:** Run `pytest tests/test_ir_metrics.py -q`. Expected: FAIL with `ModuleNotFoundError: ir_metrics`.
- [ ] **Step 3:** Copy `ir_metrics.py`. Create `bench_common.py` with the interfaces above. `dense_bench.py` stays as it is; Task 11 deletes it.
- [ ] **Step 4:** Run `pytest tests/test_ir_metrics.py -q`. Expected: PASS. Then run `python -c "import sys; sys.path.insert(0,'benchmarks'); import bench_common"`. Expected: no error.
- [ ] **Step 5:** Commit: `git commit -m "bench: stdlib metrics and shared dense helpers independent of old nrag"`

### Task 2: Chat-noise generator

The noiser is written **before** the cleaner and from its own word lists. Do not look at `nrag/lexicon.py`.

**Files:**
- Create: `benchmarks/noiser.py`
- Test: `tests/test_noiser.py` (uses the same `sys.path` insert)

**Interfaces:**
- Produces `noise(query: str, level: str, lang: str, rng: random.Random) -> str`.
  - `level` is one of `"light"`, `"medium"`, `"heavy"`. `lang` is `"th"` or `"en"`.
  - Raises `ValueError` on any other value.
- Produces `TEMPLATES: dict[str, dict[str, tuple[str, ...]]]` with keys `"th"`/`"en"` → `"greeting"`, `"trailing"`, `"emoji"`. Task 7 checks these for overlap.

**Noise elements:**
- **Greeting prefix** from `greeting`.
- **Trailing** particle or thanks from `trailing`.
- **One emoji**, appended.
- **Elongation:** repeat one letter 3–5 extra times inside a word of 3 or more letters. Latin lowercase or Thai consonants only.

**Levels (exact values from the spec):**
- **light:** with p = 0.5, add exactly one of {greeting, trailing}, chosen uniformly. Otherwise return the query unchanged.
- **medium:** greeting p = 0.6, trailing p = 0.7, emoji p = 0.3, elongation p = 0.3, each independent. If nothing was drawn, add a greeting.
- **heavy:** greeting + trailing + emoji + 2 elongations.

**Templates:**
- At least 10 per language for greeting and trailing.
- Mix punctuated and unpunctuated forms ("Hi, ", "hey ", "สวัสดีครับ ", "แอดมินคะ ", "พี่ครับ ขอถามหน่อย ").
- Trailing examples: "ครับ", "ค่ะ", "นะคะ", "ครับผม", " ขอบคุณมากค่ะ", " thx", " pls help", "??".

- [ ] **Step 1:** Write the tests:
  - `test_deterministic`: the same seed gives the same output over 50 queries.
  - `test_light_changes_about_half`: over 1000 English queries, between 400 and 600 change, and every output contains the original query as a substring.
  - `test_medium_changes_every_query`: over 500 queries, `noise(q) != q` for every one.
  - `test_heavy_adds_emoji_and_both_ends`: every output is longer than the input and contains a character from `TEMPLATES[lang]["emoji"]`.
  - `test_bad_level_raises`.
- [ ] **Step 2:** Run `pytest tests/test_noiser.py -q`. Expected: FAIL (no module).
- [ ] **Step 3:** Implement `noiser.py`.
- [ ] **Step 4:** Run `pytest tests/test_noiser.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "bench: independent chat-noise generator (light/medium/heavy)"`

### Task 3: `clean_bench.py` with the gate judge

**Files:**
- Create: `benchmarks/gates.py` and `benchmarks/clean_bench.py`
- Test: `tests/test_gates.py`

**Interfaces:**
- **Cell** (in `gates.py`): a plain `dict` with keys `dataset`, `embedder`, `lang`, `raw`, `noisy`, and optionally `clean_noisy` and `clean_raw`. Values are nDCG@10 floats.
- `phase0_verdict(cells: list[dict]) -> str` returns:
  - `"pivot"` if every cell has `raw − noisy < 0.01`;
  - else `"thai_only"` if every cell with gap ≥ 0.01 has `lang == "th"`;
  - else `"continue"`.
- `phase2_verdict(cells: list[dict]) -> tuple[str, list[str]]` returns `("ship", [])` or `("fail", reasons)`. Each reason names the cell and the broken rule: recovery `< 0.5` where gap ≥ 0.01, or `clean_raw < raw − 0.002`. Recovery is `(clean_noisy − noisy) / (raw − noisy)`.
- `conv_verdict(with_hist: dict[str, float], without_hist: dict[str, float]) -> bool` takes per-embedder nDCG@10. It returns True iff with-history ≥ without-history + 0.01 for **every** embedder.
- **CLI:** `python benchmarks/clean_bench.py --phase {0,2} [--datasets scifact nfcorpus fiqa miracl-th] [--levels light medium heavy] [--limit-docs N] [--limit-queries N] [--conv]`
  - The `--datasets` default is all four.
  - **Arms:** phase 0 runs `raw`, `noisy@level`; phase 2 adds `clean(noisy@level)` and `clean(raw)`.
  - **Noise:** each query is noised with `random.Random(f"{dataset}:{qid}:{level}")`. `lang` is `"th"` for `miracl-th`, `"en"` otherwise.
  - **Embedding cache:** corpus embeddings use `kind="corpus"`; each query arm uses its own `kind`, e.g. `"q_noisy_medium"` or `"q_cleannoisy_medium"`.
  - `--conv`: runs TopiOCQA with and without `history` (phase 2 only).
  - **Output:** appends to `benchmarks/clean_results.jsonl` and rewrites `benchmarks/clean_results.md`. The markdown has one table per level (rows are cells; columns are the arms, the gap and the recovery) and prints the verdict.
  - **Imports:** phase 2 imports `from nrag.cleaner import Cleaner` lazily. Phase 0 must not import `nrag`.

- [ ] **Step 1:** Write the tests:
  - `test_pivot_when_all_gaps_small`: cells with gaps 0.004 and 0.009 → `"pivot"`.
  - `test_continue_when_any_english_gap`: one English cell with gap 0.03 → `"continue"`.
  - `test_thai_only`: the only big gap is in the `th` cell → `"thai_only"`.
  - `test_ship`:
    - Cell A: raw 0.70, noisy 0.60, clean_noisy 0.66, clean_raw 0.699.
    - Cell B: raw 0.30, noisy 0.295, clean_noisy 0.295, clean_raw 0.299.
    - Expected: `("ship", [])`. Cell B's gap is under 0.01, so it is exempt from the recovery rule.
  - `test_fail_recovery`: clean_noisy 0.64 on cell A (40% recovery) → `"fail"`, and the reason mentions the cell.
  - `test_fail_harm`: clean_raw 0.697 on cell A → `"fail"`.
  - `test_conv_verdict`:
    - `({"a": .52, "b": .405}, {"a": .50, "b": .40})` → False, because b improves by only 0.005.
    - `({"a": .52, "b": .42}, {"a": .50, "b": .40})` → True.
- [ ] **Step 2:** Run `pytest tests/test_gates.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `gates.py` and `clean_bench.py`.
- [ ] **Step 4:** Run `pytest tests/test_gates.py -q`. Expected: PASS. Then run the free smoke test: `python benchmarks/clean_bench.py --phase 0 --datasets scifact --limit-docs 50 --limit-queries 5 --levels medium`. Expected without a key: it exits non-zero with a clear "OPENROUTER_API_KEY not set" message and makes no network embedding call.
- [ ] **Step 5:** Commit: `git commit -m "bench: clean_bench harness with per-cell gate verdicts"`

### Task 4: OWNER CHECKPOINT: run Phase 0

- [ ] **Step 1:** Stop. Ask the owner to set `OPENROUTER_API_KEY` and approve the spend. Estimate: under $5 for both embedders across the 4 datasets, mostly corpus embeddings.
- [ ] **Step 2:** Once approved, run `python benchmarks/clean_bench.py --phase 0 --levels light medium heavy`.
- [ ] **Step 3:** Report the medium-level table and the verdict to the owner:
  - `pivot`: stop the plan here.
  - `thai_only`: the owner decides scope.
  - `continue`: go to Task 5.
- [ ] **Step 4:** Commit `benchmarks/clean_results.{jsonl,md}`.

### Task 5: Rule 1 (normalize) and the public API skeleton

**Files:**
- Create: `nrag/rules.py`, `nrag/lexicon.py` (empty tuples for now) and `nrag/cleaner.py`
- Modify: `nrag/__init__.py`. Add `clean`, `Cleaner` and `clean_document` to the imports and to `__all__`, next to the old exports. Task 11 removes the old ones.
- Test: `tests/test_normalize.py` and `tests/test_api.py`

**Interfaces:**
- Produces `rules.normalize(text: str) -> str`.
- Produces `class Cleaner`:
  - `Cleaner(glossary: Mapping[str, str] | None = None)`
  - `Cleaner.__call__(self, text: str, history: Sequence[str] | None = None) -> str`
  - Pipeline order: `normalize` → `strip_markup` → `strip_filler` → empty fallback → glossary → history. Later rules are identity until their task lands.
- Produces `clean(text: str, *, history=None, glossary=None) -> str`. Without a glossary it uses a module-level default `Cleaner()`; with one, `Cleaner(glossary)`.
- Produces `clean_document(text: str) -> str`, which is `normalize` only.

**Rule 1 decisions:**
- NFKC, then drop zero-width and control characters (keep `\n` and `\t` until whitespace collapse).
- Thai digits → ASCII.
- Remove duplicate Thai tone marks and above-vowels.
- Compose sara am: `ํ` + `า` → `ำ`, including when a tone mark sits between them.
- Collapse runs of the **same** letter:
  - Thai consonants and vowels: a run of 3 or more → 1.
  - Latin **lowercase**: a run of 3 or more → 2.
  - Never inside a token that contains a digit, `.`, `/`, `@`, `_` or `:`.
  - Never uppercase.
  - Never digits.
- Collapse all whitespace to a single space and strip both ends.

- [ ] **Step 1:** Write the tests:
  - `test_normalize` (parametrized) with input → output:
    - `"มากกกก"` → `"มาก"`
    - `"goooood"` → `"good"`
    - `"book"` → `"book"`
    - `"1000"` → `"1000"`
    - `"ERR-0001"` → `"ERR-0001"`
    - `"A111"` → `"A111"`
    - `"Chapter III"` → `"Chapter III"`
    - `"www.example.com"` → `"www.example.com"`
    - `"รร.ไหนดี"` → `"รร.ไหนดี"`
    - `"๒๕๖๗"` → `"2567"`
    - `"a​b"` → `"ab"`
    - `"ｆｕｌｌ"` → `"full"`
    - `"น้ํา"` → `"น้ำ"`
    - `"นํ้า"` → `"น้ำ"`
    - `"ก่่"` → `"ก่"`
    - `"a   b\n\tc"` → `"a b c"`
  - `test_api`:
    - `clean("") == ""`
    - `clean(None)` raises `TypeError`
    - `clean(b"x")` raises `TypeError`
    - `clean_document("มากกกก **x**") == "มาก **x**"`
    - Calling `clean(q)` twice gives the same result.
    - `from nrag import clean, Cleaner, clean_document` works.
- [ ] **Step 2:** Run `pytest tests/test_normalize.py tests/test_api.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Compile every regex at module level.
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "feat(clean): rule 1 normalize + Cleaner/clean/clean_document API"`

### Task 6: Rules 2–3 (strip markup and chat filler)

**Files:**
- Modify: `nrag/rules.py`, `nrag/lexicon.py` and `nrag/cleaner.py` (wire the rules and the empty fallback)
- Test: `tests/test_strip.py`

**Interfaces:**
- Produces `rules.strip_markup(text: str) -> str` and `rules.strip_filler(text: str) -> str`.
- Produces lexicon tuples: `TH_GREETINGS`, `EN_GREETINGS`, `TH_PREAMBLES`, `EN_PREAMBLES`, `TH_THANKS`, `EN_THANKS` and `TH_PARTICLES`. Task 7 reads them.

**Rule 2 decisions:**
- Remove: emoji (Unicode emoji and pictograph ranges plus variation selectors), HTML tags matching `</?[A-Za-z][^>]*>`, `**`, `~~`, backticks, and a leading `#`+ followed by a space at line start.
- Keep: underscores, URLs, and the text between backticks.

**Rule 3 decisions:**
- **English greeting:** stripped only at the start **and** only when followed by punctuation `[,!.:]` or the end of the message.
- **English preamble:** stripped at the start when followed by whitespace. The list includes "can you tell me", "quick question:" and "i have a question:".
- **English thanks:** stripped only at the end **and** only after sentence punctuation `[.!?]` or a newline.
- **Thai greeting:** สวัสดี stripped at the start only when followed by a particle or whitespace.
- **Thai preamble:** stripped at the start, plus any trailing particle. The list includes รบกวนสอบถาม(หน่อย), ขอถามหน่อย and ขอสอบถาม.
- **Thai thanks:** ขอบคุณ(มาก)(ครับ|ค่ะ…) stripped only at the end **and** only after whitespace.
- **Thai particles:** ครับ(ผม), ค่ะ, คะ, นะคะ, นะครับ, จ้า, จ้ะ, ฮะ. Removed at the end of the message or before whitespace/punctuation. Never when the preceding character is a Thai leading vowel U+0E40–U+0E44. Bare นะ is **not** in the list.
- **Empty fallback** (in `Cleaner`): if the result after rules 1–3 is empty or punctuation-only, use `normalize(text)`.

- [ ] **Step 1:** Write the tests:
  - `test_strip_markup` (parametrized):
    - `"**refund** policy"` → `"refund policy"`
    - `"# Title"` → `"Title"`
    - ``"`pip install nrag` fails"`` → `"pip install nrag fails"`
    - `"<b>hi</b> there"` → `"hi there"`
    - `"ราคา 😅🙏"` → `"ราคา"`
    - `"https://a.com/x?y=1 ไม่เข้า"` unchanged
    - `"if a < b and c > d"` unchanged
    - `"__init__ error"` unchanged
    - `"C# error"` unchanged
  - `test_clean_chat` (parametrized, through `clean`):
    - `"สวัสดีครับ รบกวนสอบถามหน่อยค่ะ ค่าธรรมเนียมเท่าไหร่คะ"` → `"ค่าธรรมเนียมเท่าไหร่"`
    - `"Hello, how do refunds work? Thanks!"` → `"how do refunds work?"`
    - `"ได้ไหมครับ แล้วถ้าไม่มีบัตรล่ะคะ"` → `"ได้ไหม แล้วถ้าไม่มีบัตรล่ะ"`
    - `"ขอ API key ใหม่ยังไงครับ"` → `"ขอ API key ใหม่ยังไง"`
    - `"can you tell me how to reset my password"` → `"how to reset my password"`
  - `test_hazards_unchanged` (through `clean`):
    - `"คะแนนสอบออกเมื่อไหร่"`
    - `"ทีมไหนชนะ"`
    - `"ใครเป็นเจ้า"`
    - `"hello world program in python"`
    - `"Hilton hotel price"`
    - `"how to write a thank you"`
    - `"วิธีเขียนคำขอบคุณ"`
    - `"สวัสดีปีใหม่ภาษาอังกฤษ"`
  - `test_all_filler_not_empty`:
    - `clean("สวัสดีครับ") == "สวัสดีครับ"`
    - `clean("thanks!") == "thanks!"`
    - `clean("🙏") == "🙏"`. This is the normalized original; NFKC keeps the emoji.
- [ ] **Step 2:** Run `pytest tests/test_strip.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `pytest tests -q -k "strip or normalize or api"`. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "feat(clean): rules 2-3 strip markup and chat filler"`

### Task 7: Rule 4 (glossary) and the noiser-overlap guard

**Files:**
- Modify: `nrag/rules.py` and `nrag/cleaner.py`
- Test: `tests/test_glossary.py`

**Interfaces:**
- Produces `rules.make_glossary(glossary: Mapping[str, str]) -> Callable[[str], str]`. It returns identity for an empty mapping. `Cleaner.__init__` calls it once.

**Decisions:**
- Latin keys match whole tokens, case-insensitively, using `\b`.
- Thai keys match as substrings.
- One alternation regex, longest key first.
- On a match, insert ` (<full form>)` right after the matched text and keep the original casing of the match.
- If the full form already appears in the message, leave that match alone.

- [ ] **Step 1:** Write the tests:
  - `test_thai_append`: `Cleaner({"กยศ": "กองทุนเงินให้กู้ยืมเพื่อการศึกษา"})("กยศ กู้ได้กี่บาทครับ") == "กยศ (กองทุนเงินให้กู้ยืมเพื่อการศึกษา) กู้ได้กี่บาท"`
  - `test_latin_whole_token`:
    - With `{"SLA": "service level agreement"}`: `"what is our sla?"` → `"what is our sla (service level agreement)?"`
    - `"SLAs"` and `"ISLAND"` are unchanged.
  - `test_longest_first`: with `{"สปส": "สำนักงานประกันสังคม", "สปสช": "สำนักงานหลักประกันสุขภาพแห่งชาติ"}`, `"สปสช คุ้มครองอะไร"` gets only the สปสช expansion.
  - `test_no_double_expand`: input that already contains the full form is unchanged.
  - `test_clean_kwarg_matches_cleaner`: `clean(t, glossary=g) == Cleaner(g)(t)`.
  - `test_noiser_overlap_under_half`:
    - For each language and each of greeting/trailing, at most 50% of `noiser.TEMPLATES` entries may appear, after `.strip(" ,!?").lower()`, in the matching lexicon tuples.
    - Use the same `sys.path` insert as Task 2. This enforces the spec's generalization rule.
- [ ] **Step 2:** Run `pytest tests/test_glossary.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `pytest tests -q`, excluding the old-suite tests if they are slow. Expected: the new tests PASS.
- [ ] **Step 5:** Commit: `git commit -m "feat(clean): rule 4 glossary expansion"`

### Task 8: Rule 5 (history carry-over)

**Files:**
- Modify: `nrag/rules.py`, `nrag/lexicon.py` and `nrag/cleaner.py`
- Test: `tests/test_history.py`

**Interfaces:**
- Produces `rules.needs_history(text: str) -> bool`.
- Produces lexicon tuples `TH_REF_MARKERS` and `EN_REF_MARKERS`.

**Decisions:**
- **When `needs_history` is True:**
  - The text is short. If it contains Thai, that means ≤ 15 non-space characters; otherwise ≤ 4 whitespace tokens.
  - **Or** it contains a Thai marker: อันนั้น, อันนี้, ตัวนั้น, ตัวนี้, อันเดิม.
  - **Or** it starts with แล้ว and ends with ล่ะ or หละ.
  - **Or** it contains an English marker (case-insensitive): "what about", "how about", "that one", "this one", "the other one".
  - **Or** it starts with "and ".
  - Bare "it" or "that" does **not** trigger.
- **Carry:** when `history` is non-empty and `needs_history(current)`, return `f"{self(history[-1])} {current}"`. The previous turn is cleaned without history. Only the last turn is used.

- [ ] **Step 1:** Write the tests:
  - `test_thai_reference`: `Cleaner()("แล้วอันนั้นล่ะครับ", history=["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมครับ"]) == "บัตรเครดิตมีค่าธรรมเนียมรายปีไหม แล้วอันนั้นล่ะ"`
  - `test_english_reference`: `"what about the pro plan?"` with `history=["How much is the basic plan?"]` → `"How much is the basic plan? what about the pro plan?"`
  - `test_self_contained_untouched`: `"How do I reset my password on the mobile app"` with any history is unchanged.
  - `test_no_history_no_carry`: `history=None` and `history=[]` both leave a short message unchanged.
  - `test_only_last_turn`: with two history turns, only the last one is prepended.
  - `test_it_does_not_trigger`: `"Is it possible to export data to CSV from the dashboard"` is unchanged.
- [ ] **Step 2:** Run `pytest tests/test_history.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `pytest tests/test_history.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "feat(clean): rule 5 history carry-over"`

### Task 9: Performance budget

**Files:**
- Create: `benchmarks/perf_bench.py`
- Test: `tests/test_perf.py`

- [ ] **Step 1:** Write `test_long_input_linear`:
  - Input: 100 KB built from repeated mixed Thai/English/markup text, including runs like `"a" * 5000` and `"*" * 5000`.
  - `clean()` must finish in under 0.5 s and return a non-empty string.
- [ ] **Step 2:** Run it. If it fails, fix the regexes until it passes.
- [ ] **Step 3:** Write `perf_bench.py`:
  - Build 10,000 messages of about 200 characters by noising scifact queries at medium, with both languages mixed in.
  - Warm up, then time `clean()` per message with `time.perf_counter_ns`.
  - Print p50 and p99 in µs, the import time of `nrag.cleaner`, and the target line "p50 ≤ 50 µs".
- [ ] **Step 4:** Run `python benchmarks/perf_bench.py` and record the numbers in the commit message. If p50 > 50 µs, report it; the spec calls this a target, so it does not block.
- [ ] **Step 5:** Commit: `git commit -m "bench: perf budget check for clean()"`

### Task 10: OWNER CHECKPOINT: run Phase 2

- [ ] **Step 1:** Ask the owner for a go-ahead. Corpus embeddings are cached from Phase 0, so only new query arms and TopiOCQA cost money.
- [ ] **Step 2:** Run `python benchmarks/clean_bench.py --phase 2 --levels light medium heavy --conv`.
- [ ] **Step 3:** Act on the verdict:
  - **`fail` on harm:** find the rule that causes it by re-running with that rule disabled (temporary local patch). Remove or tighten the rule, then re-run.
  - **`fail` on recovery:** stop and report to the owner. Do not delete anything.
  - **`conv_verdict` False:** remove rule 5 and its tests and lexicon entries. `history` stays accepted but is ignored, and the docstring says so.
- [ ] **Step 4:** Report the tables and the verdict to the owner, and commit the results. Proceed only on `ship`.

### Task 11: Delete the old library, then repackage

**Files:**
- Delete from `nrag/`: `engine/`, `augment/`, `retrieve/`, `llm/`, `generate/`, `ingest/`, `integrations/`, `store/`, `tokenize/`, `eval/`, `app.py`, `cli.py`, `config.py`, `portable.py`, `service.py`, `tco.py`, `results.py` and `_types.py`.
- Delete from `benchmarks/`: `csc_eval.py`, `lexical_grid.py`, `consolidate.py`, `dense_bench.py`, `plot_dense.py`, `dense_results.*`, `grid_results.jsonl`, `scifact_results.*` and `lexical_tuning_v014.md`.
- Delete elsewhere:
  - `examples/demo.py`, `research/STRATEGY.md`, and every old test in `tests/` (anything not created in Tasks 1–9). Also delete `tests/conftest.py` if nothing new uses it.
  - Images in `assets/`: `perf-scifact.*`, `tco.*`, `dense-bench.svg`.
- Modify: `nrag/__init__.py` (exports `clean`, `Cleaner`, `clean_document`, `__version__ = "0.2.0"`), `pyproject.toml`, `.github/workflows/ci.yml` and `uv.lock`.
- Create: `examples/quickstart.py`, the three-line example from spec §1 with a fake `embed`.
- Test: rewrite `tests/test_release_hygiene.py`.

**`pyproject.toml` changes:**
- `dependencies = []`
- Remove `[project.scripts]` and the `eval`/`live_llm` markers.
- `optional-dependencies`: `dev = ["pytest>=7", "ruff", "mypy"]` and `bench = ["numpy>=1.23", "huggingface_hub>=0.20"]`.
- `description = "Rule-based query cleaning for RAG: a few lines, zero dependencies, no LLM."`
- `keywords = ["rag", "query-cleaning", "preprocessing", "thai", "embedding", "semantic-search", "chatbot", "retrieval"]`

**`ci.yml` changes:**
- Remove both "optional extras" steps and the `-m` marker filters.
- Smoke test: `python -c "from nrag import clean; assert clean('สวัสดีครับ ราคาเท่าไหร่ครับ') == 'ราคาเท่าไหร่'"` instead of the `nrag --version` + `Nrag(...)` block.
- Add a step asserting the wheel is ≤ 100 KB, e.g. `os.path.getsize(whl) <= 100_000`.

- [ ] **Step 1:** Write `tests/test_release_hygiene.py`:
  - `nrag.__version__ == "0.2.0"`.
  - pyproject `[project].dependencies == []`, read with `tomllib`, which needs Python 3.11+; skip on 3.10.
  - `set(nrag.__all__) == {"clean", "Cleaner", "clean_document", "__version__"}`.
  - Importing `nrag` pulls in no non-stdlib module: in a subprocess, `python -X importtime -c "import nrag"` and check that every imported top-level name is in `sys.stdlib_module_names` or is `nrag`.
- [ ] **Step 2:** Run `pytest tests/test_release_hygiene.py -q`. Expected: FAIL.
- [ ] **Step 3:** Do the deletions and modifications, then run `uv lock` to regenerate `uv.lock`. Untrack `idx_csc/` (a v0.1 index; `idx_*/` is gitignored).
- [ ] **Step 4:** Run `pytest -q`. Expected: everything passes. Run `ruff check nrag tests`. Expected: clean. Run `python -m build && python -c "import glob,os; print(os.path.getsize(glob.glob('dist/*.whl')[0]))"`. Expected: ≤ 100000.
- [ ] **Step 5:** Commit: `git commit -m "refactor!: remove v0.1 engine; nrag is now a zero-dependency query cleaner (0.2.0)"`

### Task 12: Docs for v0.2.0

**Files:**
- Modify: `README.md`, `CHANGELOG.md`, `CITATION.cff` and `CONTRIBUTING.md`

**README:**
- Order: a one-line pitch, the three-line example from spec §1, what each rule does (one line each), the measured results table copied from `benchmarks/clean_results.md` (medium level), the perf numbers from Task 9, and the install line.
- Add a "Coming from 0.1?" note: `pip install "nrag<0.2"`.
- **No number that was not measured.**
- Remove the old badges (embedding-free, vector DB, query cost). Keep the banner image reference; the owner replaces it later.

**CHANGELOG:** a `0.2.0` entry marked **Breaking**, summarizing what was removed and the pin.

**CITATION.cff and CONTRIBUTING.md:** set the version to 0.2.0, update the abstract, and in CONTRIBUTING replace the old test commands with `pytest -q`.

- [ ] **Step 1:** Make the edits.
- [ ] **Step 2:** Run `pytest -q` (the hygiene test covers versions) and `grep -rn "Nrag(\|preset=\|tantivy\|BM25" README.md CONTRIBUTING.md`. Expected: no hits.
- [ ] **Step 3:** Commit: `git commit -m "docs: v0.2.0 README, changelog, citation"`

Publishing to PyPI and merging to `main` are the owner's call. They are not part of this plan.
