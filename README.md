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

Users type to a chatbot the way they type to a person: *"hi there! how do I reset my password?? thanks 🙏"*, *"สวัสดีค่ะ อยากทราบว่าค่าส่งไปเชียงใหม่เท่าไหร่คะ"*, *"and who starred in it?"*. Greetings, thanks, polite particles, emoji and stretched letters all go into the search query. In our tests, large amounts of this noise, added by a script, lowered the scores of all eight retrievers. NRAG removes the common forms with fixed rules, in about 50 µs, before your existing embedder sees the text.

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

The metric is nDCG@10, from 0 to 1. Eight retrievers were tested: BM25, TF-IDF and six embedders.

| Situation | Change with NRAG | Worth it? |
|---|---|---|
| English messages with a lot of chat noise | +6% (Qwen3-Embedding-4B) to +37% (TF-IDF), mean of three datasets | Yes, most of all with keyword search or a small embedder |
| Thai messages with a lot of chat noise | BM25 +81%, TF-IDF +19%, multilingual embedders +3% to +19% | Yes |
| A medium amount of noise, English | +1% to +6%, mean of three datasets | A little. In 6 of 30 tests, Thai included, the confidence interval includes zero |
| Follow-up questions such as "who directed it?", on the conversations the rule was developed on (TopiOCQA) | +59% to +119% with `history` | Promising, but see the next row |
| Follow-up questions in conversations the rule had not seen (MTRAG, BM25 only) | 0.218 to 0.235, +0.018 [−0.002, +0.039] | Not shown yet. Try it on your own conversations first |
| Real posts from two Thai sites | −0.002 to +0.005 (absolute) | No. The posts are long, so a greeting or a particle is a small part of them. In one of 16 tests the loss was significant |
| Messages with no noise | within ±0.0007 (absolute), on average | It changes almost nothing |
| Search with no model at all, `Index()` | +0.02 to +0.15 (absolute) over BM25 on plain words, four query sets; up to +0.22 on real Thai posts with the code on `main` | When you can't run an embedder. A good embedder finds more |
| Cost per message | about 50 µs, no model call, no dependency | |

What to know before you quote these numbers:

- **The noise is synthetic.** A script added greetings, thanks, polite particles, emoji and stretched letters to the real queries of scifact, nfcorpus, fiqa and MIRACL-th (Thai). The percentages depend on the retriever and on how much noise your users type.
- **The scores are partly in-sample.** The rules were improved while watching the noise scores, and the English follow-up rule was developed on the same TopiOCQA conversations it is scored on.
- **The `history` gain is much smaller on new conversations.** On 339 follow-ups from MTRAG's cloud and government documents, searched with BM25, `history` missed the threshold set before scoring (at least +0.02, with the interval above zero). Government questions gained 0.037 and cloud questions lost 0.003. A simple rule that adds the previous message when it sees a pronoun scored 0.228, and rewrites by people 0.245. On 182 harder follow-ups (MTRAG-UN) the scores were 0.343 without history, 0.348 with it and 0.363 for the pronoun rule. None of the differences between NRAG and the pronoun rule is significant. Embedders have not been tested on these conversations ([plan](https://github.com/NineNatthanarong/NRAG/blob/b47affb/docs/conversation-holdout-plan.md), [script](https://github.com/NineNatthanarong/NRAG/blob/b47affb/benchmarks/mtrag_bench.py)).
- **Some messages get worse.** With a lot of noise, over all 30 tests, 11% of the queries gained a relevant result in the top 3 and 2% lost one. With `history` on TopiOCQA, 16% to 23% of follow-ups gained one and 3% to 7% lost one. We read the 20 worst losses of one embedder: nearly all were conversations that had moved to another topic, where the first message pulls the search back. After cleaning, the worst losses we read (bge-m3, fiqa and MIRACL-th) had leftovers the rules don't know, such as "asap" or `รบกวนหน่อย`, or a stretched word cut to one letter too few, such as "spliting" and `พรค`.
- **History sent with a new question costs a little:** up to 0.013 nDCG@10 (fiqa, MIRACL-th). In a simulated mix on six embedders, `history` paid off once 10% of messages were follow-ups. Your break-even may differ ([docs/diy-vs-nrag.md](https://github.com/NineNatthanarong/NRAG/blob/main/docs/diy-vs-nrag.md)).
- **A careful regex scores about the same on English.** In that comparison `to_query()` did not find more than a well-written regex. What it adds is that numbers, codes, negations and names such as "Hey Jude" survive.

![Bar chart: search score (nDCG@10) of BM25 on messages with heavy chat noise. Thai: 0.272 without NRAG, 0.494 with it, +81%. English: 0.290 without, 0.382 with, +32%. Embedding models gain less: +3% to +19% in Thai, +6% to +25% in English.](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/assets/bench-noise.png)

![Column chart: search score (nDCG@10) on English messages with heavy chat noise, before and after to_query(), mean of scifact, nfcorpus and fiqa. TF-IDF 0.26 to 0.35 (+37%), BM25 0.29 to 0.38 (+32%), all-MiniLM-L6-v2 0.34 to 0.43 (+25%), bge-base-en-v1.5 0.39 to 0.49 (+24%), bge-m3 0.39 to 0.44 (+13%), text-embedding-3-small 0.46 to 0.51 (+12%), multilingual-e5-large 0.43 to 0.48 (+11%), Qwen3-Embedding-4B 0.55 to 0.58 (+6%).](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/assets/bench-models.png)

Lexical retrievers and small English embedders lose the most to noise, so they gain the most from `to_query()`. Qwen3-Embedding-4B, the only LLM-based embedder tested, gains +6% from cleaning and +60% from `history` on TopiOCQA. Follow-up questions have their own chart under [Benchmark details](https://github.com/NineNatthanarong/NRAG#benchmark-details).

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
5. **History:** when the message looks like a follow-up (`"who directed it?"`, `"แล้วราคาล่ะ"`), it is led by the conversation's first message that has content, then the latest earlier message that has content, each cleaned and cut to at most its first 200 characters: `"and for students?"` after `"Do you ship to Japan?"` and `"How much is the premium plan?"` becomes `"Do you ship to Japan? How much is the premium plan? and for students?"`. Follow-ups are spotted by their words, not their meaning: a short English message with a pronoun (*it*, *this*, *they*, ...), with *else*, *other*, *another*, *besides* or *also*, or a short lower-case one with *the* (`"what about the price?"`), a Thai message of up to 15 characters that names nothing to search for (`"ราคาเท่าไหร่"`) or ends in ล่ะ (`"สีดำล่ะ"`), or a bare `"ok"` or `"ครับ"` counts. So a new short question such as `"is this store open on Sunday?"` gets the earlier messages too, and after a change of topic the first message still leads.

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
index.add(chunks, ids, titles=titles)                       # returns None; titles optional
index.search(message, k=5, history=earlier_user_messages)   # [(id, score), ...], best first; k is 10 by default

chat = Session(index)          # or let a Session keep the conversation
chat.search(message, k=5)      # chat.reset() to start a new one
```

`Index(variants=True)`, `Index(synonyms=...)` and the Thai changes marked "new" below are on `main` and not yet on PyPI, where the latest version is 0.4.0.

- **Which path a query takes:** any Thai character in the cleaned query sends it down the Thai path; any other query takes the English path. A mixed query such as `ราคา iphnoe` is ranked as Thai, so its English words lose the typo rescue below. A query finds nothing in a corpus written only in the other language. In a `Session`, a Thai title carried into an English follow-up sends it down the Thai path too.
- **English path:** three BM25 runs fused by reciprocal rank: Snowball-stemmed words re-scored by score regularisation, character 4-grams (they survive typos), and stemmed words expanded by RM3 feedback. The score is the fusion score, comparable only within one search. `Index(fusion=False)` ranks by one plain BM25 run over stemmed words (no fusion, regularisation or RM3): English queries search about 10 to 25 times faster and the index is a third to half the size. It costs 0.006 to 0.018 nDCG@10 on the original queries and 0.011 to 0.041 under heavy chat noise, where the loss is significant on all three English sets.
- **English misspellings and word families (new, off by default):** `Index(variants=True)` lets a word also match its family (`write` and `wrote`) at a fifth of a match, and lets a word that no document has match the words one slip away. It works with and without fusion, and never changes a Thai query.
- **Thai path:** BM25 over Thai words and character bigrams, with question words (`อะไร`, `เมื่อไหร่`, `กี่`, ...) left out, plus a boost for matches in `titles`. When documents have titles, the first 100 are re-ranked twice. A document moves up when its title is in the query as whole words. It also moves up when it holds the kind of answer asked: a year or month for "when" (`เมื่อไหร่`), a digit for "how many" (`กี่`). Without pythainlp, Thai is searched by character bigrams and question words stay in, which scores 0.653 instead of 0.695 on MIRACL-th. `add(..., lead=first_passage_flags)` with `search(..., lead_prior=0.1)` also lifts the first passage of each article. It is off by default; on MIRACL-th's full corpus it adds +0.035.
- **Thai, new:** a title also counts when the message names it with or without a class noun (`ประเทศญี่ปุ่น`, `ญี่ปุ่น`) or in another spelling of the same sound (`จ๊อบส์`, `จ็อบส์`), and the passages of an article named in the message share the credit for the title's own words. In a message of more than 10 words, character bigrams count less and rare words more. A number followed by the classifier asked for lifts a document further (`กี่รูป` is answered by `12 รูป`), as does a number with a unit of what is measured (`สูงเท่าไร`, `12 เมตร`).
- **Thai synonyms (new, optional):** `Index(synonyms={"หมอ": {"แพทย์": 0.5}})` lets a word also match the words you list, each at its own weight. It needs pythainlp. No table is shipped, and its effect on your data is for you to measure.
- **`Session`:** passes the earlier messages as `history`. When a follow-up carries them in, it repeats the message and adds the title of the previous answer's best document. On TopiOCQA dev (2,514 turns) it scores 0.310 against 0.283 for `Index.search(..., history=...)`: +0.027 [+0.018, +0.035], conversations resampled. This was measured on English conversations only, and TopiOCQA dev is not pristine (the history rule was designed on it), so read the gain as somewhat optimistic. Without titles it ranks exactly as `search` with `history`.
- `add()` can be called again after searching. Do not call it while another thread searches.

### Search quality

![Bar chart: search score (nDCG@10) on real Thai posts. Web forum: plain BM25 0.043, NRAG 0.4.0 0.116, NRAG 0.5.0 0.259. Health sites: 0.062, 0.147, 0.177.](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/assets/bench-index.png)

nDCG@10 on the test splits with the original queries:

| | scifact | nfcorpus | fiqa | MIRACL-th, 57k sample |
|---|---|---|---|---|
| `Index()` (0.4.0 scores 0.691 on MIRACL-th) | 0.691 | 0.337 | 0.255 | 0.695 |
| `Index(fusion=False)` | 0.682 | 0.319 | 0.249 | 0.695 |
| `Index(variants=True)` | 0.691 | 0.339 | 0.258 | same as `Index()` |
| BM25 on plain words | 0.662 | 0.304 | 0.232 | 0.546 |
| all-MiniLM-L6-v2 (English) | 0.645 | 0.317 | 0.369 | 0.007 |
| bge-m3 | 0.644 | 0.316 | 0.413 | 0.883 |
| multilingual-e5-large | 0.703 | 0.339 | 0.438 | 0.870 |
| text-embedding-3-small | 0.732 | 0.385 | 0.449 | 0.598 |
| bge-base-en-v1.5 (English) | 0.742 | 0.375 | 0.404 | 0.016 |
| Qwen3-Embedding-4B | 0.776 | 0.410 | 0.591 | 0.866 |

`Index()` beats BM25 on plain words on all four, by +0.023 to +0.149. Against the embedders, with paired 95% intervals:

- **scifact:** it beats all-MiniLM-L6-v2 and bge-m3 (+0.046, +0.047). For multilingual-e5-large the interval of the difference includes zero.
- **nfcorpus:** it beats bge-m3 (+0.021). For all-MiniLM-L6-v2 and multilingual-e5-large the interval includes zero.
- **On both:** bge-base-en-v1.5, text-embedding-3-small and Qwen3-Embedding-4B beat it by 0.04 to 0.09.
- **fiqa:** every embedder beats it, by 0.11 to 0.34. Its questions are worded unlike their answers.
- **Thai (MIRACL-th):** it beats text-embedding-3-small by +0.097 and trails the other multilingual embedders by 0.17 to 0.19. The two English-only embedders do not work on Thai at all.

So it does not replace a good embedder: it is search with no model, or a first stage.

**One misspelled word per query.** We put one random slip into one word of each English query. This is where `variants=True` helps:

| | scifact | nfcorpus | fiqa |
|---|---|---|---|
| `Index()` | 0.671 | 0.277 | 0.226 |
| `Index(variants=True)` | 0.681 | 0.323 | 0.249 |
| `Index(fusion=False)` | 0.655 | 0.174 | 0.209 |
| `Index(fusion=False, variants=True)` | 0.673 | 0.300 | 0.237 |

The gain is significant everywhere except `Index(variants=True)` on scifact. On correctly spelled queries the change is between 0 and +0.005, significant only on nfcorpus without fusion (+0.005), and under heavy chat noise it goes both ways (−0.004 to +0.004, none significant). With fusion, recall@100 on nfcorpus fell by 0.010 under that noise. That is why it is off by default.

**Real Thai posts.** Two sets of posts people wrote on Thai sites (from the public `clips/mqa` data), 1,500 posts each. A post counts as answered when its own answer is found. Nobody judged the other answers, so compare rows only.

| | web forum, 27,824 answers | health sites, 20,000 answers |
|---|---|---|
| `Index()` | 0.259 | 0.177 |
| `Index()` in 0.4.0 | 0.116 | 0.147 |
| BM25 on plain words | 0.043 | 0.062 |
| TF-IDF | 0.143 | 0.120 |
| bge-m3 | 0.345 | 0.300 |
| multilingual-e5-large | 0.379 | 0.306 |
| text-embedding-3-small | 0.123 | 0.091 |
| Qwen3-Embedding-4B | 0.354 | 0.379 |

The two English-only embedders score 0.03 or less. Every difference between `Index()` and another row is significant. The rules for long messages were developed on other posts from the same source, and the health answers are a sample of about 150,000 that keeps every correct one, so those scores run high. `to_query()` changed the text of about 80% of the posts and these scores by −0.002 to +0.005. In 5 of 16 tests a loss of more than 0.002 can't be ruled out, and for Qwen3-Embedding-4B on the forum the loss is significant (−0.0020 [−0.0038, −0.0001]).

**All of Thai Wikipedia.** On MIRACL-th's full corpus (542,166 passages) `Index()` scores 0.592. That is +0.008 over 0.4.0, and the interval [−0.002, +0.018] includes zero. With `lead_prior=0.1` it scores 0.628, +0.017 [+0.008, +0.025] over 0.4.0 with the same setting. No embedder was run on the full corpus.

The settings were chosen on train and dev splits, but earlier test results suggested some of the rules and the test sets have been used more than once, so read the gains as somewhat optimistic.

### Search speed

`Index` is pure Python and runs on the CPU, so it suits thousands to tens of thousands of chunks. To time it on this data:

```bash
python benchmarks/retrieve_bench.py --data-dir datasets --sections --cost
```

| | chunks | build | memory | search p50 (p99) | `fusion=False`: build, memory, p50 |
|---|---|---|---|---|---|
| scifact | 5.2k | 3.2 s | 66 MB | 13 ms (30 ms) | 2.3 s, 25 MB, 0.6 ms |
| fiqa | 58k | 23 s | 328 MB | 59 ms (113 ms) | 11 s, 125 MB, 6.0 ms |
| MIRACL-th (Thai, with pythainlp) | 57k | 36 s | 339 MB | 56 ms (161 ms) | same search |
| Thai web forum, long posts | 28k | 12 s | 116 MB | 23 ms (79 ms) | same search |

One run each on an Apple M4 that was busy with other programs (load average 4 to 9), so an idle machine should be faster. Memory is what the index keeps. The whole process peaked at 137 to 569 MB, dataset included. 0.4.0, timed next to it, took about the same time, except on the long Thai posts, where a search took 104 ms. `variants=True` adds about 1 to 3 ms to a search. No embedder or LLM rewriter was timed, so these numbers don't say how much faster NRAG is than either.

## Benchmark details

Eight retrievers were measured on four datasets. Real queries were wrapped in synthetic chat noise at three levels, then searched four ways: raw, noisy, `to_query(noisy)` and `to_query(raw)`. The metric is nDCG@10, with 95% paired-bootstrap confidence intervals. The noise generator was written apart from the cleaner, and a test caps how many of its templates the cleaner may remove (at most half). The cleaner was still improved while watching these numbers (for example the stretched-letter rules), so read the noise results as in-sample. On 2026-12-23 BM25 and TF-IDF were run again from scratch, and the embedders were scored again from the vectors saved in the earlier run. The cleaner has not changed since 0.3.0, and every mean came out the same. For the embedders that confirms the scoring, not the providers' vectors. The `to_document()` and unrelated-history figures are from earlier runs of the same rules.

TopiOCQA is searched over 20,000 passages that include every correct one, and MIRACL-th over a 57,000-passage sample, so scores run higher than on the full collections.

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
- "—" means an English-only model. Both score under 0.02 on Thai with or without cleaning.

The other measurements, in short:

- **Heavy noise:** `to_query()` recovers 66–104% of the loss in all 30 cells, every gain's interval above zero (above 100%, the cleaned query scores a little above the original). The largest is BM25 on Thai: noise costs it 50%, and `to_query()` wins back 81% (+0.221).
- **Clean queries:** the mean of `to_query(raw)` stays within ±0.0007 nDCG@10 of `raw` in all 30 cells. We accept a loss of up to 0.002: in 29 cells the whole confidence interval is inside that, and in one it is just outside (TF-IDF on MIRACL-th, −0.0007 [−0.0021, 0]). `to_query()` changes 1% to 6% of these queries. Over all cells, 2 of 14,566 results lost their hit in the top 3 and 4 gained one.
- **On TopiOCQA, history (rule 5) helps even with no noise.** On new conversations the gain is not shown yet (see [Results](https://github.com/NineNatthanarong/NRAG#results)). TopiOCQA dev has 2,514 turns of real human conversations. 205 of them open a conversation and have no history, so the table shows the other 2,309. Over all 2,514 the gain is 44% to 77%. The intervals resample whole conversations. The English follow-up rule was developed on these turns, so this result is in-sample:

![Bar chart: search score (nDCG@10) of BM25 on follow-up questions, without and with history. On TopiOCQA, the conversations the rule was built on: 0.102 to 0.224, +119%. On new conversations from MTRAG: 0.218 to 0.235, +8%, not proven.](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/assets/bench-history.png)

| retriever | without history | with history | gain [95% CI] |
|---|---|---|---|
| BM25 | 0.1022 | 0.2235 | +0.1213 [+0.1042, +0.1401] |
| TF-IDF | 0.1126 | 0.2336 | +0.1210 [+0.1032, +0.1389] |
| all-MiniLM-L6-v2 | 0.1535 | 0.2954 | +0.1419 [+0.1222, +0.1610] |
| bge-base-en-v1.5 | 0.1942 | 0.3326 | +0.1384 [+0.1167, +0.1609] |
| multilingual-e5-large | 0.2043 | 0.3473 | +0.1430 [+0.1231, +0.1631] |
| bge-m3 | 0.2049 | 0.3263 | +0.1215 [+0.1003, +0.1439] |
| OpenAI text-embedding-3-small | 0.2189 | 0.3651 | +0.1462 [+0.1239, +0.1696] |
| Qwen3-Embedding-4B | 0.2378 | 0.3809 | +0.1431 [+0.1209, +0.1644] |

**Where it helps least:**

- Large LLM-based embedders (Qwen3-Embedding-4B) already tolerate noise, so they gain least from cleaning; on TopiOCQA they still gain from `history`.
- Light noise barely hurts any retriever, so there is little to recover.
- `to_query()` does not correct typos, on purpose: a spell checker would damage queries that were already right. (`Index(variants=True)` tolerates them inside its own search.)
- `to_document()` matters only for messy documents (hidden characters, full-width text). On published corpora that are already clean it changed nothing measurable. On deliberately dirtied corpora it gave +0.007 to +0.018 in 5 of 13 cells.

## Speed

On an Apple M4, measured with `benchmarks/perf_bench.py` over 10,000 synthetic chat messages averaging 208 characters:

- **Per call:** median (p50) 47 µs and p99 78 µs on a quiet machine. Six runs on 2026-12-23, with other programs busy, gave 51 to 61 µs and 85 to 168 µs.
- **Import:** 16 to 21 ms cold.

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

Add `--all-langs` to run the English-only embedders on Thai too, and `--datasets th-forum th-health --levels` for the real Thai posts. The embeddings added on 2026-12-23 (English-only models on Thai, all six on the real posts) cost $0.60; a run from an empty cache costs more. Not run, because of cost: embedders on the full MIRACL-th corpus and on all 150,000 health answers.

Each run takes a cost cap, `--cost-cap` ($5 by default). Embeddings are cached in `.bench_cache/`.

The `nrag.retrieve` numbers come from [`benchmarks/retrieve_bench.py`](https://github.com/NineNatthanarong/NRAG/blob/main/benchmarks/retrieve_bench.py), with no model and no key (pythainlp installed; its docstring lists each section and its run time):

```bash
HF_HUB_OFFLINE=1 python benchmarks/retrieve_bench.py --data-dir datasets
```

`--full` adds the full MIRACL-th corpus (about 3 GB of memory), `--cost` the cost table, and `--dense` the embedder comparison from a `clean_bench.py` phase-2 run. The expected numbers are in `benchmarks/results/retrieve_bench.json`.

## License

MIT. `nrag/_snowball.py` is the Snowball English stemmer under BSD-3-Clause; its notice is in the file. The word endings in `nrag/_variants.py` were counted over WordNet 3.0, Copyright 2006 by Princeton University, used under the [WordNet license](https://wordnet.princeton.edu/license-and-commercial-use).
