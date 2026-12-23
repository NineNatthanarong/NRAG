# Adapt NRAG into an existing system, without installing it

For a coding agent working in someone else's project, and for the people reviewing its work. Describes NRAG 0.4.0.

NRAG turns a chat message into a better search query with deterministic rules: no model, no network, standard library only. Everything lives in a few files under MIT, so a project can copy or port the parts it needs and own them.

```text
"Hello! How do I reset my password? Thanks in advance 🙏"        ->  "How do I reset my password?"
"and how much is it?", after "What is the price of the iPhone 16?"  ->  "What is the price of the iPhone 16? and how much is it?"
```

## Step 1: Find the seam

In the target project, find the one place where the user's message becomes a search query, just before the embedder, BM25 or search API is called. Note:

- the language and runtime version
- the languages users write in (NRAG's word lists cover English and Thai only)
- whether earlier **user** messages are available there
- any cleaning, query rewriting or typo fixing already present

Done when you can name the file and function, and list real or realistic messages that reach it. If an LLM already rewrites each message into a standalone query, the history rule duplicates it, and the remaining rules may gain little.

## Step 2: Choose the rules

| Symptom in the target system | Rule | Cases in `adapt_cases.json` |
|---|---|---|
| Hidden characters, full-width letters, Thai marks in the wrong order, stretched letters (`มากกกก`, `goooood`) | 1. Normalize | `normalize`, `stretched_query` |
| Emoji, HTML tags, `**bold**` in messages | 2. Strip markup | `markup` |
| Greetings, thanks, sign-offs, Thai polite particles | 3. Strip filler | `filler_en`, `filler_en_keep`, `filler_th`, `filler_th_keep` |
| In-house abbreviations that documents spell out | 4. Glossary | `glossary` |
| Follow-ups that make no sense alone (`"who directed it?"`) | 5. History | `history` |
| No embedder, or a weak keyword search | [Search methods](#search-methods) | none |

What was measured, as nDCG@10 (conditions and confidence intervals are in the [README](https://github.com/NineNatthanarong/NRAG#results)):

- **Rules 1 to 3 together:** +6% to +37% under heavy chat noise on three English datasets, for 8 retrievers. The noise is synthetic. At medium noise, +1% to +6%. On clean queries, no change beyond ±0.0007. Keyword search and small embedders gain most; large LLM-based embedders gain least.
- **Rule 5:** +44% to +77% on English follow-up questions (TopiOCQA). This is in-sample: the rule was tuned on those conversations. An unrelated new question sent with history loses up to 0.013.
- **Rule 4:** no retrieval measurement.

Done when each rule is marked use or skip, with the reason taken from step 1.

## Step 3: Bring the code in

Clone the source into a temporary folder outside the project: `git clone --depth 1 https://github.com/NineNatthanarong/NRAG`. Without git, download files with `curl` from `https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/<path>`. Web-page readers may summarise or cut a file, and the regexes and Thai strings must arrive byte for byte. `nrag/rules.py` and `nrag/lexicon.py` are about 1,000 lines each: read them in parts, to the end. The comments beside each regex say which real message forced it.

**Python 3.10 or later: copy.** Put `nrag/cleaner.py`, `nrag/rules.py` and `nrag/lexicon.py` in one package folder of the project. They import only each other and the standard library, and behave exactly like the library. Call `to_query(text, history=..., glossary=...)`. To leave a rule out, remove its call in `cleaner.Cleaner`, or do not pass `history` or `glossary`.

**Any other language: port.** Follow the [rule map](#rule-map) and [porting notes](#porting-notes), one rule at a time, running its cases before starting the next.

Either way:

- Record the NRAG commit you took the code from, so a later comparison is possible.
- The MIT licence requires its copyright and permission notice (`LICENSE`) to stay with copies of substantial portions. `nrag/_snowball.py` carries its own BSD-3-Clause notice in the file.

## Step 4: Wire it in

- Search with the cleaned text. Keep the original message for the chat model, the interface and the logs.
- If the embedder needs a prefix (`"query: "`), add it after cleaning.
- `history` is the earlier user messages, oldest first, without assistant replies.
- Rules 2 to 5 are for queries only, so existing document vectors stay valid. Rule 1 may also run on documents (`to_document`), per chunk and after chunking because it collapses newlines. That means re-embedding them, and on corpora that were already clean it changed nothing measurable.

## Step 5: Check it

1. **Cases.** [`tests/data/adapt_cases.json`](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/tests/data/adapt_cases.json) is a list of `{"rule", "call", "text", "history"?, "glossary"?, "expected"}`, where `call` is `to_query` or `to_document`. Expected values are NRAG's own output. `to_query` cases go through the whole pipeline, so where you skipped a rule, a case that also needs it can differ: explain each difference.
2. **Hazards.** [`tests/data/hazards.json`](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/tests/data/hazards.json) holds 324 phrases that look like chat but are content (`"Hey Jude lyrics"`). English ones should come back as rule 1 leaves them; Thai ones may lose only polite particles at the end of a word. `tests/test_hazards.py` lists the 8 English titles NRAG is known to get wrong.
3. **The project's own data.** Run its product names, codes and real messages through the function and read every before/after pair. If it has a retrieval evaluation, compare scores with and without the change.

Done when every case for the chosen rules passes or its difference is explained, and no content word is lost from the project's own messages.

## Rule map

The order matters. `cleaner.Cleaner` runs it:

1. `rules.normalize`. An empty result returns `""`.
2. `rules.strip_markup`
3. `rules.strip_filler`. If no word is left, go back to the output of rule 1: `"thanks!"` stays `"thanks!"`.
4. The function built by `rules.make_glossary`
5. `rules.needs_history` decides whether the message is a follow-up. If so, prepend the first earlier message with content, then the latest one with content among the last 3, each cleaned by rules 1 to 4 and cut at a space to at most 200 characters. Drop duplicates.
6. `rules.collapse_runs`, on the finished query only

| Rule | Decides | Word lists |
|---|---|---|
| 1 | `rules.normalize`, `rules.collapse_runs` | `lexicon.EN_DOUBLE_LETTER_WORDS` |
| 2 | `rules.strip_markup` | none |
| 3, start of message | `rules.strip_filler`, `rules._LEADING` | `lexicon.EN_GREETINGS`, `lexicon.EN_GREETING_NEXT`, `lexicon.EN_PREAMBLES`, `lexicon.TH_GREETINGS`, `lexicon.TH_PREAMBLES` |
| 3, end of message | `rules._EN_THANKS`, `rules._TH_THANKS` | `lexicon.EN_THANKS`, `lexicon.EN_SIGNOFFS`, `lexicon.EN_CLOSINGS`, `lexicon.TH_THANKS` |
| 3, Thai particles | `rules._TH_PARTICLE_END`, `rules._drop_particle` | `lexicon.TH_PARTICLES`, `lexicon.TH_PARTICLE_WORDS` |
| 3, words asked about | `rules._about_words`, `rules._MENTION` | none |
| 4 | `rules.make_glossary` | the project's own |
| 5 | `rules.needs_history`, `rules.opens_topic`, `rules.is_ack` | `lexicon.EN_REF_MARKERS`, `lexicon.EN_PRONOUNS`, `lexicon.EN_FUNCTION_WORDS`, `lexicon.TH_REF_MARKERS`, `lexicon.ACKS` |

The principle behind every guard: **a harm is worse than a miss.** Leaving a "thanks" in costs a little; removing "Hello" from "Hello Kitty backpack" loses the question. A word list says what filler looks like, and position (start, end, after punctuation, not inside quotes) says whether it may go. Keep both halves when you simplify or add another language.

Shortcuts that look equivalent and are not:

- Deleting `[^\w\s]` destroys Thai: its vowel and tone marks are not `\w`.
- Replacing `คะ` everywhere turns `คะแนน` (score) into `แนน`.
- Collapsing repeated digits turns `$4,000` into `$4,00`.
- Removing stop words turns "did NOT refund" into "did refund".
- Prepending history to every message ruins new questions. The gate in `rules.needs_history` is the valuable part.

## Porting notes

- **Print the final regexes.** Many are assembled from the word lists at import. From a clone, with nothing installed and Python 3.10 or later: `python -c "from nrag import rules; print(rules._EN_GREETING.pattern)"`.
- **Regex engine.** The rules rely on lookbehind, lookahead and backreferences (`([a-z])\1{2,}` finds stretched letters). Go's `regexp` and Rust's `regex` support none of them: use an engine that does, or write those checks in code.
- **Unicode classes.** Python's `\w`, `\b` and `\s` are Unicode-aware here. In JavaScript they are ASCII-only for `\w` and `\b` even with the `u` flag: use `[\p{L}\p{N}_]` for `\w`, and write `\b` as lookarounds on it.
- **Syntax to convert for JavaScript.** `.pattern` does not show flags, so check the source for `re.IGNORECASE`. Then turn `(?P<name>` into `(?<name>`, a leading `(?i)` into the `i` flag, and `[^\W\d_...]` into a lookahead plus the word class. Drop the backslash from escaped spaces and other characters the `u` flag rejects. `(?i:...)` and `(?-i:...)` need a recent engine (Node 24 accepts them).
- **Code points.** Lengths and the 200-character cut count code points, not UTF-16 units or bytes.
- **Anchoring.** `pattern.match(s)` in Python matches at the start only. `m.lastgroup == "stay"` means the opener was recognised but must be kept.
- **NFKC.** `rules.normalize` protects some characters from it (`10⁶` must not become `106`) and repairs Thai sara am afterwards, which NFKC splits.

## Search methods

`nrag/retrieve.py` ranks chunks with BM25 and no model. Its parts can be added separately to an existing keyword search:

| Method | Where | What it is for |
|---|---|---|
| Stemmed words | `retrieve._terms` | matching English word forms |
| Character 4-grams, as a second run | `retrieve._grams` | English typos and word variants |
| Reciprocal-rank fusion of the runs | `retrieve.Index._ranking` | combining rankings without tuning scores |
| RM3 feedback | `retrieve.Index._feedback` | words the top documents share |
| Score regularisation | `retrieve.Index._regularized` | lifting documents similar to other good ones |
| Thai words plus character bigrams | `retrieve._thai` | Thai has no spaces; dictionary words need pythainlp |
| Title and answer-type boosts | `retrieve.Index._thai_ranking` | Thai questions, when documents have titles |

As a whole it beats BM25 on plain words on all four test sets, and every embedder tested beats it on at least one: see the [table in the README](https://github.com/NineNatthanarong/NRAG#search-without-an-embedder). A project with a good embedder needs only the rules above. To copy it in Python, take `nrag/retrieve.py` and `nrag/_snowball.py` as well.
