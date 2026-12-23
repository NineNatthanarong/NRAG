<div align="center">

<img src="https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/assets/banner.png" alt="nrag: clean chat messages before you embed them. heyyy where is my orderrr?? becomes where is my order??" width="100%">

<br/>

![python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)
![license](https://img.shields.io/badge/license-MIT-22c55e)
![dependencies](https://img.shields.io/badge/dependencies-0-7c3aed)
[![CI](https://github.com/NineNatthanarong/NRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/NineNatthanarong/NRAG/actions/workflows/ci.yml)

# NRAG: query cleaning for RAG

**A method for cleaning chat messages before you search with them. Fixed rules, no LLM. Copy the code into your project, or install the library.**

</div>

---

Users type to a chatbot the way they type to a person: *"hi there! how do I reset my password?? thanks 🙏"*, *"สวัสดีค่ะ อยากทราบว่าค่าส่งไปเชียงใหม่เท่าไหร่คะ"*, *"and who starred in it?"*. Greetings, thanks, polite particles, emoji and stretched letters all go into the search query. In our tests, large amounts of this noise lowered the scores of all eight retrievers. NRAG removes the common forms with fixed rules, in about 50 µs, before your existing embedder sees the text.

```text
"Hello! How do I reset my password? Thanks in advance 🙏"   ->  "How do I reset my password?"
"สวัสดีค่ะ อยากทราบว่าค่าส่งไปเชียงใหม่เท่าไหร่คะ ขอบคุณค่ะ 😊"     ->  "ค่าส่งไปเชียงใหม่เท่าไหร่"
"**Where** is my parcel??? pleeease help"                  ->  "Where is my parcel???"
"and how much is it?"  (after "What is the price of the iPhone 16?")
                         ->  "What is the price of the iPhone 16? and how much is it?"
```

It works with any embedder or search engine (OpenAI, bge-m3, e5, Qwen3-Embedding, BM25, TF-IDF) because it only changes the text. English and Thai are supported.

| Use NRAG when | Skip it when |
|---|---|
| Users type chat messages into a RAG or keyword search | Queries are already short keywords |
| You search with BM25, TF-IDF or a small embedder | An LLM already rewrites every message into a standalone query |
| Follow-ups such as "and how much is it?" find the wrong chunks | You need typo correction before embedding |
| Your users write English or Thai | Your users write other languages |

## Use the method without installing anything

NRAG is a method first. You don't have to trust or add a new package: the rules are plain, MIT-licensed code that you can read, copy and own.

1. **Normalize** the text: Unicode, hidden characters, stretched letters.
2. **Strip emoji and markup.**
3. **Strip greetings, thanks and polite particles**, judged by position as well as by word, so "Hey Jude chords" stays whole.
4. **Expand your abbreviations** (optional).
5. **Add earlier user messages**, only when the message is a follow-up.

Search with the result, and give the chat model the original message.

**[ADAPT.md](https://github.com/NineNatthanarong/NRAG/blob/main/ADAPT.md) has these steps as short standalone code blocks**, with measured results, limits and test cases. With BM25 under heavy synthetic chat noise, that compact code raises nDCG@10 from 0.592 to 0.649 on scifact and from 0.272 to 0.468 on Thai MIRACL, and leaves scores on clean queries unchanged.

To have a coding agent do it (Claude Code, Codex, Cursor, ...), paste this inside your project:

```text
Improve search quality in this project with the NRAG query-cleaning method, without installing NRAG as a dependency.

1. Read https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/ADAPT.md in full. It has the method as short code blocks, and the steps for adapting them. If you need the full rules, get the source with git clone into a temporary folder outside this project.
2. Find where this project turns a user's message into a search query. Tell me which NRAG rules would help here, which would not and why, and wait for my go-ahead before you change code.
3. Add the rules we agreed on, in this project's own language and style, and keep NRAG's licence notice with any code you copy or port.
4. Run NRAG's test cases for those rules, then show me before/after pairs for messages typical of this project, and anything that got worse.
```

## Or use the library

The library is the full version of the rules, for Python projects where a dependency is fine:

```python
from nrag import to_query

q = to_query(user_message, history=earlier_user_messages)   # str -> str
hits = vector_db.search(embed(q))                           # your existing code, unchanged
```

[Install](#install) · [API](#api) · [Search without an embedder](#search-without-an-embedder)

## Results

8 retrievers, nDCG@10, with paired-bootstrap 95% confidence intervals. The chat noise is synthetic: our own generator adds greetings, thanks, polite particles, emoji and stretched letters to the real queries of scifact, nfcorpus, fiqa and MIRACL-th (Thai). The follow-up questions are real conversations (TopiOCQA, English).

- **Heavy noise: +6% to +37% nDCG@10 after `to_query()`** on the three English datasets, winning back 75–88% of what the noise cost. Across all 30 retriever × dataset cells it wins back 66–104%, and every gain is significant. On Thai, BM25 gains +81%. At medium noise the gain is +1% to +6%.
- **Follow-up questions: +44% to +77% with `history`** (+0.11 to +0.13 nDCG@10) over searching the follow-up alone, for all 8 retrievers. English only, and in-sample: the English follow-up rule was tuned on these TopiOCQA turns. The cost: a new question sent with unrelated history loses up to 0.013 nDCG@10 (fiqa, MIRACL-th), on the six embedders the trade pays once 10% of messages are follow-ups ([docs/diy-vs-nrag.md](https://github.com/NineNatthanarong/NRAG/blob/main/docs/diy-vs-nrag.md)).
- **Already-clean queries: within ±0.0007 nDCG@10** of the original in all 30 cells.

![Dumbbell chart. to_query() wins back 75 to 88% of what heavy chat noise costs, on scifact, nfcorpus and fiqa. Gain over the noisy query at heavy noise: TF-IDF +37%, BM25 +32%, all-MiniLM-L6-v2 +25%, bge-base-en-v1.5 +24%, bge-m3 +13%, text-embedding-3-small +12%, multilingual-e5-large +11%, Qwen3-Embedding-4B +6%.](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/assets/bench-noise.png)

Lexical retrievers and small English embedders lose the most to noise, so they gain the most from `to_query()`. Qwen3-Embedding-4B, the only LLM-based embedder tested, gains +6% from cleaning but +46% from `history`:

![Dumbbell chart. On TopiOCQA follow-up questions, passing history raises nDCG@10 by 44 to 77% (+0.11 to +0.13) for all 8 retrievers, from BM25 +77% to bge-m3 +44%.](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/assets/bench-history.png)

Per-dataset tables and the method are under [Benchmark details](https://github.com/NineNatthanarong/NRAG#benchmark-details).

## Install

```bash
pip install nrag
```

Python 3.10+. No dependencies.

> **Coming from 0.1?** 0.2.0 replaces the old embedding-free RAG engine (`Nrag`, presets, CLI) with this cleaner. To keep the old library: `pip install "nrag<0.2"`.

## What it does

`to_query()` applies five rules in order:

1. **Normalize:** Unicode forms, hidden characters, full-width letters, repeated whitespace, and stretched letters (`มากกกก` → `มาก`, `goooood` → `good`). In a query, a letter repeated four or more times that this leaves goes to one letter as a last step (`aaaaand` → `and`, `high-faaaaat` → `high-fat`, `PLEEEEASE` → `PLEASE`), unless the word is only that run (`yyyy-MM-dd`) or a `#`/`@` tag or URL (`#ffffff`).
2. **Strip markup:** emoji, HTML tags, `**bold**` and `~~strike~~` markers, and a `#` heading at the start of the message before a capital letter (`# Reset password`).
3. **Strip filler:** greetings, thanks, sign-offs and Thai polite particles at the start or end of the message (`hi there`, `thanks in advance`, `ครับ`, `ค่ะ`), and Thai particles at the end of each clause. English thanks or a sign-off at the end goes only after a `.`, `!` or `?`: in `"where is my order, thanks"` it stays. A word that may be the question itself stays: `"Hey Jude chords"`, `"hi all my invoices are missing"` and `"what does lmk mean"` are left alone.
4. **Glossary (optional):** your abbreviations are expanded in place, keeping the abbreviation: `ROI` → `ROI (return on investment)`.
5. **History:** when the message looks like a follow-up (`"who directed it?"`, `"แล้วราคาล่ะ"`), it is led by the conversation's first message that has content, then the latest earlier message that has content, each cleaned and cut to at most its first 200 characters: `"and for students?"` after `"Do you ship to Japan?"` and `"How much is the premium plan?"` becomes `"Do you ship to Japan? How much is the premium plan? and for students?"`. Follow-ups are spotted by their words, not their meaning: a short English message with a pronoun (*it*, *this*, *they*, ...), with *else*, *other*, *another*, *besides* or *also*, or a short lower-case one with *the* (`"what about the price?"`), a Thai message of up to 15 characters, or a bare `"ok"` or `"ครับ"` counts. So a new short question such as `"is this store open on Sunday?"` gets the earlier messages too, and after a change of topic the first message still leads.

The rules are not meant to change anything else: casing, word order, URLs, the values of numbers and the punctuation inside the question stay. What can still change:

- **How characters are written.** Rule 1 turns Thai digits and full-width text into plain characters (`๑๒๓` → `123`), curly quotes into straight ones, `½` into `1/2`, and line breaks into spaces.
- **A word that mattered.** The rules match words and positions, not meaning, so they can be wrong about a message. Keep the original for the chat model, and [test on your own messages](https://github.com/NineNatthanarong/NRAG/blob/main/site/how-to.mdx#test-nrag-on-your-own-data).

Rules 1 and 2 also run inside backticks, so tags, `**bold**` markers, emoji and stretched letters in inline code go as anywhere else, and the backticks around code are removed. If a message is nothing but filler (`"thanks!"`), it is returned normalized rather than emptied (with `history`, a bare `"ok"` or `"ครับ"` still gets the earlier message, as in rule 5).

## API

```python
from nrag import to_query, Cleaner, to_document

to_query(text, *, history=None, glossary=None) -> str
```

`to_query()` applies all five rules above: normalize, strip markup, strip filler, glossary, history. Rules 4 and 5 act only when you pass `glossary` and `history`.

- `history` is the list of the user's previous messages, oldest first. The latest earlier message is looked for in the last three; the first is the earliest one with content.
- `glossary` maps an abbreviation to its full form. Keys in Latin letters match whole words in any case. A key that is also an everyday word (`IT`, `US`, `OR`) must be typed in capitals: `"fix it"` stays as it is, and so does `"it support"`. In a message with Thai in it, any case matches (`"ฝ่าย it"`).

```python
cleaner = Cleaner(glossary={"ROI": "return on investment"})   # build once, reuse
cleaner("hi, how do I compute ROI? thanks!")                  # 'how do I compute ROI (return on investment)?'
```

`to_document(text) -> str` applies rule 1 only. Use it on documents before you embed and store them. Call it per chunk, after chunking: it collapses newlines. Greetings and thanks are left in documents, where they can be content.

In a chatbot, with your own `embed`, `search` and `chat_model`:

```python
from nrag import to_document, to_query

vectors = embed([to_document(chunk) for chunk in chunks])     # once, after chunking
earlier = []                                                  # this user's messages, oldest first


def answer(message):
    query = to_query(message, history=earlier)                # cleaned: for search only
    hits = search(embed([query])[0], vectors, k=5)            # positions in chunks
    earlier.append(message)
    return chat_model(message, [chunks[i] for i in hits])     # the original message
```

Non-`str` input raises `TypeError`. The functions are pure: no I/O, no global state, thread-safe.

Examples for Qdrant, LangChain, LlamaIndex and FastAPI, how to test NRAG on your own data, and what it can't do are in the [how-to page](https://github.com/NineNatthanarong/NRAG/blob/main/site/how-to.mdx).

## Search without an embedder

`nrag.retrieve.Index` keeps your chunks in memory and ranks them by BM25, with the message cleaned by `to_query()` and the chunks by `to_document()`. No model, standard library only. For Thai, `pip install "nrag[thai]"` adds pythainlp's word segmenter.

```python
from nrag.retrieve import Index, Session

index = Index()                                             # Index(fusion=False): faster, a little less accurate
index.add(chunks, ids, titles=titles)                       # titles optional
index.search(message, k=5, history=earlier_user_messages)   # [(id, score), ...], best first

chat = Session(index)          # or let a Session keep the conversation
chat.search(message, k=5)      # chat.reset() to start a new one
```

- **Which path a query takes:** any Thai character in the cleaned query sends it down the Thai path; any other query takes the English path. A mixed query such as `ราคา iphnoe` is ranked as Thai, so its English words lose the typo rescue below. A query finds nothing in a corpus written only in the other language. In a `Session`, a Thai title carried into an English follow-up sends it down the Thai path too.
- **English path:** three BM25 runs fused by reciprocal rank: Snowball-stemmed words re-scored by score regularisation, character 4-grams (they survive typos), and stemmed words expanded by RM3 feedback. The score is the fusion score, comparable only within one search. `Index(fusion=False)` ranks by one plain BM25 run over stemmed words (no fusion, regularisation or RM3): English queries search about 10 to 25 times faster and the index is a third to half the size. It costs 0.006 to 0.018 nDCG@10 on the original queries and 0.011 to 0.041 under heavy chat noise, where the loss is significant on all three English sets.
- **Thai path:** BM25 over Thai words and character bigrams, with question words (`อะไร`, `เมื่อไหร่`, `กี่`, ...) left out, plus a boost for matches in `titles`. When documents have titles, the first 100 are re-ranked twice. A document moves up when its title is in the query as whole words. It also moves up when it holds the kind of answer asked: a year or month for "when" (`เมื่อไหร่`), a digit for "how many" (`กี่`). Without pythainlp, Thai is searched by character bigrams and question words stay in, which scores 0.652 instead of 0.691 on MIRACL-th. `add(..., lead=first_passage_flags)` with `search(..., lead_prior=0.1)` also lifts the first passage of each article. It is off by default; on MIRACL-th's full corpus it adds +0.026.
- **`Session`:** passes the earlier messages as `history`. When a follow-up carries them in, it repeats the message and adds the title of the previous answer's best document. On TopiOCQA dev (2,514 turns) it scores 0.310 against 0.283 for `Index.search(..., history=...)`: +0.027 [+0.018, +0.035], conversations resampled. This was measured on English conversations only, and TopiOCQA dev is not pristine (the history rule was designed on it), so read the gain as somewhat optimistic. Without titles it ranks exactly as `search` with `history`.
- `add()` can be called again after searching. Do not call it while another thread searches.

nDCG@10 on the test splits with the original queries; every setting was chosen on the train/dev splits:

| | scifact | nfcorpus | fiqa | MIRACL-th |
|---|---|---|---|---|
| `Index()` | 0.691 | 0.337 | 0.255 | 0.691 |
| `Index(fusion=False)` | 0.682 | 0.319 | 0.249 | 0.691 |
| BM25 on plain words | 0.662 | 0.304 | 0.232 | 0.546 |
| all-MiniLM-L6-v2 | 0.645 | 0.317 | 0.369 | – |
| bge-m3 | 0.644 | 0.316 | 0.413 | 0.883 |
| multilingual-e5-large | 0.703 | 0.339 | 0.438 | 0.870 |
| text-embedding-3-small | 0.732 | 0.385 | 0.449 | 0.598 |
| bge-base-en-v1.5 | 0.742 | 0.375 | 0.404 | – |
| Qwen3-Embedding-4B | 0.776 | 0.410 | 0.591 | 0.866 |

`Index()` beats BM25 on plain words on all four. How it compares with the embedders (paired CIs):

- **scifact:** it beats all-MiniLM-L6-v2 and bge-m3 (+0.046, +0.047) and ties multilingual-e5-large.
- **nfcorpus:** it beats bge-m3 (+0.021) and ties all-MiniLM-L6-v2 and multilingual-e5-large.
- **On both:** bge-base-en-v1.5, text-embedding-3-small and Qwen3-Embedding-4B beat it by 0.04 to 0.09.
- **fiqa:** every embedder beats it, by 0.11 to 0.34; its questions are worded unlike their answers.
- **Thai:** it beats text-embedding-3-small by +0.092 and trails the multilingual embedders by 0.18 to 0.19.

So it does not replace a good embedder: it is search with no model, or a first stage.

MIRACL-th here is the benchmark's 57k-passage sample. On the full corpus (542,166 passages), `Index()` scores 0.585, and 0.4.0's Thai rules add +0.074 [+0.060, +0.090] there. The rules were picked on MIRACL-th train, but the ideas came from looking at earlier test results, so read that gain as somewhat optimistic. One fix came after the test splits were scored ("how many" no longer fires on `กี่` inside `เกี่ยว`); it changed 4 queries.

Cost on the Apple M4 below, one run each (load average 2 to 3), from `benchmarks/retrieve_bench.py --cost`:

| | chunks | build | memory | search p50 (p99) | `fusion=False`: build, memory, p50 |
|---|---|---|---|---|---|
| scifact | 5.2k | 2.7 s | 62 MB | 11 ms (25 ms) | 1.6 s, 21 MB, 0.4 ms |
| fiqa | 58k | 14 s | 327 MB | 40 ms (71 ms) | 8 s, 125 MB, 4.4 ms |
| MIRACL-th (Thai, with pythainlp) | 57k | 25 s | 298 MB | 38 ms (102 ms) | 24 s, 162 MB, same search |

It is pure Python, so it suits thousands to tens of thousands of chunks.

## Benchmark details

Eight retrievers were measured on four datasets. Real queries were wrapped in synthetic chat noise at three levels, then searched four ways: raw, noisy, `to_query(noisy)` and `to_query(raw)`. The metric is nDCG@10, with 95% paired-bootstrap confidence intervals. The noise generator was written apart from the cleaner, and a test caps how many of its templates the cleaner may remove (at most half). The cleaner was still improved while watching these numbers (for example the stretched-letter rules), so read the noise results as in-sample. All numbers are from the 0.3.0 cleaner, which 0.4.0 does not change.

Full report (Thai), with every table and the method: [docs/benchmark-report.md](https://github.com/NineNatthanarong/NRAG/blob/main/docs/benchmark-report.md).

**Medium noise.** Each cell gives the nDCG@10 lost to noise (as a percentage of raw), then the share of that loss `to_query()` recovers, with the gain in brackets:

| retriever | scifact | nfcorpus | fiqa | miracl-th (Thai) |
|---|---|---|---|---|
| BM25 | −1.7% → 52% (+0.006†) | −20.9% → 66% (+0.042) | −6.9% → 43% (+0.007) | −19.3% → 69% (+0.073) |
| TF-IDF | −2.0% → 59% (+0.007†) | −19.8% → 73% (+0.044) | −10.2% → 40% (+0.007) | −4.5% → 77% (+0.014) |
| all-MiniLM-L6-v2 | −2.7% → 90% (+0.016) | −10.4% → 64% (+0.021) | −8.1% → 68% (+0.020) | — |
| bge-base-en-v1.5 | −2.6% → 88% (+0.017) | −11.7% → 64% (+0.028) | −6.2% → 65% (+0.016) | — |
| multilingual-e5-large | −0.6% → small gap | −10.8% → 35% (+0.013) | −3.3% → 52% (+0.007†) | −2.0% → 72% (+0.013) |
| bge-m3 | −0.8% → small gap | −12.0% → 27% (+0.010) | −5.5% → 46% (+0.010) | −3.2% → 56% (+0.016) |
| OpenAI text-embedding-3-small | −1.5% → 94% (+0.010†) | −7.5% → 47% (+0.013) | −4.7% → 53% (+0.011) | −8.9% → 55% (+0.029) |
| Qwen3-Embedding-4B | −1.3% → small gap | −5.3% → 46% (+0.010) | −2.8% → 53% (+0.009) | −0.6% → small gap |

How to read the table:

- † marks a gain whose confidence interval includes 0.
- "small gap" means noise cost less than 0.01, so no percentage is given.
- "—" means an English-only model, not run on Thai.

The other measurements, in short:

- **Heavy noise:** `to_query()` recovers 66–104% of the loss in all 30 cells, every gain significant (above 100%, the cleaned query scores a little above the original). The largest is BM25 on Thai: noise costs it 50%, and `to_query()` wins back 81% (+0.221).
- **Clean queries:** `to_query(raw)` stays within ±0.0007 nDCG@10 of `raw` in every cell. One drop is statistically significant: −0.0006 for all-MiniLM-L6-v2 on fiqa.
- **History (rule 5) helps even with no noise.** On TopiOCQA (2,514 turns of real human conversations), passing `history` improves every retriever by 44–77%. The English follow-up rule was tuned on these turns, so this result is in-sample:

| retriever | without history | with history | gain [95% CI] |
|---|---|---|---|
| BM25 | 0.1448 | 0.2563 | +0.1114 [+0.0988, +0.1242] |
| TF-IDF | 0.1528 | 0.2639 | +0.1111 [+0.0990, +0.1237] |
| all-MiniLM-L6-v2 | 0.2017 | 0.3320 | +0.1303 [+0.1163, +0.1446] |
| bge-base-en-v1.5 | 0.2460 | 0.3731 | +0.1271 [+0.1130, +0.1415] |
| multilingual-e5-large | 0.2549 | 0.3862 | +0.1313 [+0.1168, +0.1464] |
| bge-m3 | 0.2547 | 0.3663 | +0.1116 [+0.0974, +0.1265] |
| OpenAI text-embedding-3-small | 0.2664 | 0.4006 | +0.1342 [+0.1187, +0.1499] |
| Qwen3-Embedding-4B | 0.2875 | 0.4189 | +0.1314 [+0.1162, +0.1466] |

**Where it helps least:**

- Large LLM-based embedders (Qwen3-Embedding-4B) already tolerate noise, so they gain least from cleaning; they still gain from `history`.
- Light noise barely hurts any retriever, so there is little to recover.
- Typos are not corrected, on purpose: a spell checker would damage queries that were already right.
- `to_document()` matters only for messy documents (hidden characters, full-width text). On published corpora that are already clean it changed nothing measurable. On deliberately dirtied corpora it gave +0.007 to +0.018 in 5 of 13 cells.

## Speed

On an Apple M4, measured with `benchmarks/perf_bench.py` over 10,000 synthetic chat messages averaging 208 characters:

- **Per call:** median (p50) 47.1 µs, p99 78.2 µs.
- **Import:** about 16 ms cold.

## Reproducing the benchmark

The harness in [`benchmarks/`](https://github.com/NineNatthanarong/NRAG/tree/main/benchmarks) is not part of the installed package. First install the extras from a checkout:

```bash
pip install -e ".[bench]"
```

BM25 and TF-IDF run locally, free, with no key:

```bash
python benchmarks/clean_bench.py --phase 2 --conv --models bm25 tfidf
```

Embedders run through OpenRouter. Price the run first (no key; needs the datasets, which the free lexical run above downloads):

```bash
python benchmarks/clean_bench.py --phase 2 --conv --dry-run
```

Then run it:

```bash
OPENROUTER_API_KEY=... python benchmarks/clean_bench.py --phase 2 --conv
```

Each run takes a cost cap, `--cost-cap` ($5 by default). Embeddings are cached in `.bench_cache/`.

The `nrag.retrieve` numbers come from [`benchmarks/retrieve_bench.py`](https://github.com/NineNatthanarong/NRAG/blob/main/benchmarks/retrieve_bench.py), with no model and no key (pythainlp installed; its docstring lists each section and its run time):

```bash
HF_HUB_OFFLINE=1 python benchmarks/retrieve_bench.py --data-dir datasets
```

`--full` adds the full MIRACL-th corpus (about 3 GB of memory), `--cost` the cost table, and `--dense` the embedder comparison from a `clean_bench.py` phase-2 run. The expected numbers are in `benchmarks/results/retrieve_bench.json`.

## License

MIT. `nrag/_snowball.py` is the Snowball English stemmer under BSD-3-Clause; its notice is in the file.
