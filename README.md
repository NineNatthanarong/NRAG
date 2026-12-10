<div align="center">

<img src="https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/assets/banner.png" alt="nrag: clean chat messages before you embed them. heyyy where is my orderrr?? becomes where is my order??" width="100%">

<br/>

![python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)
![license](https://img.shields.io/badge/license-MIT-22c55e)
![dependencies](https://img.shields.io/badge/dependencies-0-7c3aed)
[![CI](https://github.com/NineNatthanarong/NRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/NineNatthanarong/NRAG/actions/workflows/ci.yml)

**Clean chat messages before you embed them. One line, zero dependencies, no LLM.**

</div>

---

Users type to a chatbot the way they type to a person: *"hi there! how do I reset my password?? thanks 🙏"*, *"สวัสดีค่ะ อยากทราบว่าค่าส่งไปเชียงใหม่เท่าไหร่คะ"*, *"and who starred in it?"*. Greetings, thanks, polite particles, emoji and stretched letters all go into the embedding and pull the search away from the question. NRAG removes them with deterministic rules, in about 50 µs, before your existing embedder sees the text.

```python
from nrag import clean

q = clean(user_message, history=chat_history)   # str -> str
hits = vector_db.search(embed(q))               # your existing code, unchanged
```

```text
"Hello! How do I reset my password? Thanks in advance 🙏"   ->  "How do I reset my password?"
"สวัสดีค่ะ อยากทราบว่าค่าส่งไปเชียงใหม่เท่าไหร่คะ ขอบคุณค่ะ 😊"     ->  "ค่าส่งไปเชียงใหม่เท่าไหร่"
"**Where** is my parcel??? pleeease help"                  ->  "Where is my parcel???"
"and how much is it?"  (after "What is the price of the iPhone 16?")
                         ->  "What is the price of the iPhone 16? and how much is it?"
```

It works with any embedder or search engine (OpenAI, bge-m3, e5, Qwen3-Embedding, BM25, TF-IDF) because it only changes the text. English and Thai are supported.

## Results

8 retrievers, nDCG@10, with paired-bootstrap 95% confidence intervals. The chat noise is synthetic: our own generator adds greetings, thanks, polite particles, emoji and stretched letters to the real queries of scifact, nfcorpus, fiqa and MIRACL-th (Thai). The follow-up questions are real conversations (TopiOCQA, English).

- **Heavy noise: +5% to +30% nDCG@10 after `clean()`** on the three English datasets, winning back 60–69% of what the noise cost. Across all 30 retriever × dataset cells it wins back 53–97%, and every gain is significant. On Thai, BM25 gains +81%. At medium noise the gain is +1% to +5%.
- **Follow-up questions: +17% to +23% with `history`** (+0.03 to +0.06 nDCG@10) over searching the follow-up alone, for all 8 retrievers. English only, and in-sample: the English follow-up rule was tuned on these TopiOCQA turns.
- **Already-clean queries: within ±0.0007 nDCG@10** of the original in all 30 cells.

![Dumbbell chart. clean() wins back 60 to 69% of what heavy chat noise costs, on scifact, nfcorpus and fiqa. Gain over the noisy query at heavy noise: TF-IDF +30%, BM25 +26%, all-MiniLM-L6-v2 +20%, bge-base-en-v1.5 +19%, bge-m3 +10%, text-embedding-3-small +9%, multilingual-e5-large +8%, Qwen3-Embedding-4B +5%.](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/assets/bench-noise.png)

Lexical retrievers and small English embedders lose the most to noise, so they gain the most from `clean()`. Qwen3-Embedding-4B, the only LLM-based embedder tested, gains +5% from cleaning but +21% from `history`:

![Dumbbell chart. On TopiOCQA follow-up questions, passing history raises nDCG@10 by 17 to 23% (+0.03 to +0.06) for all 8 retrievers, from TF-IDF +23% to bge-m3 +17%.](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/assets/bench-history.png)

Per-dataset tables and the method are under [Benchmark details](https://github.com/NineNatthanarong/NRAG#benchmark-details).

## Install

```bash
pip install nrag
```

Python 3.10+. No dependencies.

> **Coming from 0.1?** 0.2.0 replaces the old embedding-free RAG engine (`Nrag`, presets, CLI) with this cleaner. To keep the old library: `pip install "nrag<0.2"`.

## What it does

`clean()` applies five rules in order:

1. **Normalize:** Unicode forms, hidden characters, full-width letters, repeated whitespace, and stretched letters (`มากกกก` → `มาก`, `goooood` → `good`; a run of capitals such as `PLEEEASE` is kept).
2. **Strip markup:** emoji, HTML tags, `**bold**` and `~~strike~~` markers, and a `#` heading at the start of the message before a capital letter (`# Reset password`).
3. **Strip filler:** greetings, thanks, sign-offs and Thai polite particles at the start or end of the message (`hi there`, `thanks in advance`, `ครับ`, `ค่ะ`), and Thai particles at the end of each clause. English thanks or a sign-off at the end goes only after a `.`, `!` or `?`: in `"where is my order, thanks"` it stays. A word that may be the question itself stays: `"Hey Jude chords"`, `"hi all my invoices are missing"` and `"what does lmk mean"` are left alone.
4. **Glossary (optional):** your abbreviations are expanded in place, keeping the abbreviation: `ROI` → `ROI (return on investment)`.
5. **History:** when the message looks like a follow-up (`"who directed it?"`, `"แล้วราคาล่ะ"`), the latest earlier message that has content is cleaned, cut to at most its first 200 characters, and put in front of it. Follow-ups are spotted by their words, not their meaning: a short English message with a pronoun (*it*, *this*, *they*, ...), a Thai message of up to 15 characters, or a bare `"ok"` or `"ครับ"` counts, so a new short question such as `"is this store open on Sunday?"` gets the earlier message too.

Everything else is kept: casing, numbers, URLs, punctuation inside the question, and the text of code. Rules 1 and 2 still run inside backticks, so tags, `**bold**` markers, emoji and stretched letters in inline code go as anywhere else, and the backticks around code are removed. If a message is nothing but filler (`"thanks!"`), it is returned normalized rather than emptied (with `history`, a bare `"ok"` or `"ครับ"` still gets the earlier message, as in rule 5).

## API

```python
from nrag import clean, Cleaner, clean_document

clean(text, *, history=None, glossary=None) -> str
```

- `history` is the list of the user's previous messages, oldest first. At most the last three are read.
- `glossary` maps an abbreviation to its full form. Keys in Latin letters match whole words in any case, so a key that is also an everyday word expands that word too: with `{"IT": "information technology"}`, `"fix it"` becomes `"fix it (information technology)"`.

```python
cleaner = Cleaner(glossary={"ROI": "return on investment"})   # build once, reuse
cleaner("hi, how do I compute ROI? thanks!")                  # 'how do I compute ROI (return on investment)?'
```

`clean_document(text) -> str` applies rule 1 only. Use it on documents before you embed and store them. Call it per chunk, after chunking: it collapses newlines. Greetings and thanks are left in documents, where they can be content.

Non-`str` input raises `TypeError`. The functions are pure: no I/O, no global state, thread-safe.

## Benchmark details

Eight retrievers were measured on four datasets. Real queries were wrapped in synthetic chat noise at three levels, then searched four ways: raw, noisy, `clean(noisy)` and `clean(raw)`. The metric is nDCG@10, with 95% paired-bootstrap confidence intervals. The noise generator was written apart from the cleaner, and a test caps how many of its templates the cleaner may remove (at most half). The cleaner was still improved while watching these numbers (for example the stretched-letter rule), so read the noise results as in-sample. All numbers were re-checked against the 0.2.0 cleaner.

Full report (Thai), with every table and the method: [docs/benchmark-report.md](https://github.com/NineNatthanarong/NRAG/blob/main/docs/benchmark-report.md).

**Medium noise.** Each cell gives the nDCG@10 lost to noise (as a percentage of raw), then the share of that loss `clean()` recovers, with the gain in brackets:

| retriever | scifact | nfcorpus | fiqa | miracl-th (Thai) |
|---|---|---|---|---|
| BM25 | −1.7% → 65% (+0.007†) | −20.9% → 56% (+0.036) | −6.9% → 49% (+0.008) | −19.3% → 69% (+0.073) |
| TF-IDF | −1.9% → 75% (+0.009) | −19.8% → 64% (+0.038) | −10.2% → 41% (+0.007) | −4.5% → 77% (+0.014) |
| all-MiniLM-L6-v2 | −2.7% → 63% (+0.011†) | −10.4% → 54% (+0.018) | −8.1% → 73% (+0.022) | — |
| bge-base-en-v1.5 | −2.6% → 72% (+0.014) | −11.7% → 64% (+0.028) | −6.2% → 55% (+0.014) | — |
| multilingual-e5-large | −0.6% → small gap | −10.8% → 27% (+0.010) | −3.3% → 49% (+0.007†) | −2.0% → 72% (+0.013) |
| bge-m3 | −0.8% → small gap | −12.0% → 27% (+0.010) | −5.5% → 43% (+0.010) | −3.2% → 56% (+0.016) |
| OpenAI text-embedding-3-small | −1.5% → 79% (+0.009†) | −7.5% → 42% (+0.012) | −4.7% → 50% (+0.010) | −8.9% → 55% (+0.029) |
| Qwen3-Embedding-4B | −1.3% → small gap | −5.3% → 42% (+0.009) | −2.8% → 43% (+0.007) | −0.6% → small gap |

How to read the table:

- † marks a gain whose confidence interval includes 0.
- "small gap" means noise cost less than 0.01, so no percentage is given.
- "—" means an English-only model, not run on Thai.

The other measurements, in short:

- **Heavy noise:** `clean()` recovers 53–97% of the loss in all 30 cells, every gain significant. The largest is BM25 on Thai: noise costs it 50%, and `clean()` wins back 81% (+0.221).
- **Clean queries:** `clean(raw)` stays within ±0.0007 nDCG@10 of `raw` in every cell. One drop is statistically significant: −0.0006 for all-MiniLM-L6-v2 on fiqa.
- **History (rule 5) helps even with no noise.** On TopiOCQA (2,514 turns of real human conversations), passing `history` improves every retriever by 17–23%. The English follow-up rule was tuned on these turns, so this result is in-sample:

| retriever | without history | with history | gain [95% CI] |
|---|---|---|---|
| BM25 | 0.1448 | 0.1763 | +0.0315 [+0.0236, +0.0405] |
| TF-IDF | 0.1528 | 0.1886 | +0.0358 [+0.0282, +0.0435] |
| all-MiniLM-L6-v2 | 0.2017 | 0.2452 | +0.0435 [+0.0340, +0.0527] |
| bge-base-en-v1.5 | 0.2459 | 0.2935 | +0.0475 [+0.0371, +0.0579] |
| multilingual-e5-large | 0.2549 | 0.3039 | +0.0490 [+0.0384, +0.0592] |
| bge-m3 | 0.2547 | 0.2980 | +0.0433 [+0.0328, +0.0545] |
| OpenAI text-embedding-3-small | 0.2664 | 0.3263 | +0.0599 [+0.0490, +0.0698] |
| Qwen3-Embedding-4B | 0.2875 | 0.3484 | +0.0609 [+0.0506, +0.0715] |

**Where it helps least:**

- Large LLM-based embedders (Qwen3-Embedding-4B) already tolerate noise, so they gain least from cleaning; they still gain from `history`.
- Light noise barely hurts any retriever, so there is little to recover.
- Typos are not corrected, on purpose: a spell checker would damage queries that were already right.
- `clean_document()` matters only for messy documents (hidden characters, full-width text). On published corpora that are already clean it changed nothing measurable. On deliberately dirtied corpora it gave +0.007 to +0.018 in 5 of 13 cells.

## Speed

On an Apple M4, measured with `benchmarks/perf_bench.py` over 10,000 synthetic chat messages averaging 208 characters:

- **Per call:** median (p50) 47.6 µs, p99 83.1 µs.
- **Import:** about 18 ms cold.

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

## License

MIT
