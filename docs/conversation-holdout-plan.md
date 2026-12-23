# Plan: conversations NRAG was not developed on

Written 2026-12-23, before any score on the cloud or govt conversations was computed. Changes
after that point go in "Amendments" at the end, with the reason.

## Questions

1. Does `to_query(message, history=...)` find better passages than searching the follow-up
   alone, and than a simple pronoun regex?
2. How much of a local LLM rewriter's gain does it capture when both see the same text, and at
   what time per message?
3. Does better retrieval change the final answer?

## Frozen inputs

| Input | Version |
|---|---|
| NRAG | commit `e5eaa6a` (`nrag/` is identical to release 0.4.0) |
| Conversations | [IBM/mt-rag-benchmark](https://github.com/IBM/mt-rag-benchmark) `e0970de1`, Apache-2.0 |
| Rewriter and answerer | Qwen3-4B-Instruct-2507, Q4_K_M GGUF (`unsloth`, `a06e946b`), llama.cpp, greedy |
| Embedder | bge-base-en-v1.5, f16 GGUF (`CompendiumLabs`, `24914efd`), CLS pooling, query prefix from the model card |

Everything runs on one laptop, with no paid API. Models are only measuring tools here; the
library has none.

The benchmark ships two sets of human conversations. They are always reported separately:

- **MTRAG** scores every answerable turn of a conversation.
- **MTRAG-UN** scores one turn per conversation, picked by its authors for being hard. Its
  history gains cannot be read as an average over real chat.

| Domain | Role | Passages | MTRAG conversations / follow-ups | MTRAG-UN conversations / follow-ups |
|---|---|---:|---:|---:|
| cloud | test | 72,442 | 26 / 163 | 86 / 81 |
| govt | test | 49,607 | 28 / 176 | 105 / 101 |
| clapnq (Wikipedia) | shakedown | 183,408 | 29 / 180 | 83 / 74 |
| fiqa | shakedown | 61,022 | 27 / 156 | 58 / 53 |

FiQA was used to develop NRAG, and Wikipedia conversations (TopiOCQA) too. Both are used here only
to check the scripts, time the models and choose the answer sample size. Follow-ups are turns after
the first. A conversation's messages come from `generation_tasks/*.jsonl`.

QReCC is left out: the "else" and "the" rules were written after reading its test examples.

## Query arms

| Arm | Query |
|---|---|
| `raw` | the message as typed |
| `none` | `to_query(message)` |
| `pronoun` | previous user message + message if it holds a pronoun: the existing arm in `benchmarks/clean_bench.py` |
| `nrag` | `to_query(message, history=earlier user messages)` |
| `first_prev`, `all` | first + previous, or every earlier message, always added |
| `llm` | the LLM's rewrite, from the earlier **user messages only**, the same text NRAG gets |
| `llm_answers` | the same LLM, also shown the assistant's earlier answers. A separate arm: NRAG cannot see these |
| `human` | the rewrite shipped with MTRAG (not available for MTRAG-UN) |

The LLM prompt and its three examples are the ones used in the project's earlier TopiOCQA
experiment, unchanged. It is not tuned further.

## Retrieval

- Primary: BM25 (`benchmarks/lexical.py`), nDCG@10, follow-up turns. It does no cleaning of its own,
  so no arm gets a second pass of NRAG.
- Secondary: bge-base-en-v1.5; `nrag.retrieve.Index`, whose search also cleans every arm's query;
  Hit@5 and Recall@10.
- 95% intervals from 10,000 bootstrap resamples of whole conversations, seed 0. Conversations with
  the same opening question count as one. Every comparison asserts that both arms scored the same turns.

## What counts as success

Decided on MTRAG cloud + govt together, BM25, follow-ups.

| Claim | Needed |
|---|---|
| History helps | `nrag` − `none` at least +0.02, interval above 0 |
| Better than a simple regex | `nrag` − `pronoun` at least +0.005, interval above 0 |
| Close to an LLM | interval of `nrag` − `llm` entirely above −0.02 |
| It generalises | the first claim also holds on MTRAG-UN, and `nrag` − `none` is positive in each of cloud and govt |

An interval that includes 0 is reported as "not shown", never as "equal". With 54 conversations,
a real difference of about 0.01 to 0.02 may well be missed.

Also reported whatever the outcome: the share of the LLM's gain that NRAG captures; the share of
follow-ups where history was added; turns that lost or gained at least 0.1 nDCG@10; turns whose
relevant passage left or entered the top 5; and examples of the worst losses.

Time per message is given to the nearest order of magnitude: the laptop is in use.

## Final answers

- The answerer gets the whole conversation, assistant turns included, and the top 5 BM25 passages of
  one arm. Only the passages differ between arms: `none`, `nrag`, `llm`, plus the human-marked
  passages (`oracle`) and no passages (`closed`).
- Identical input gives identical output, so it is generated once.
- Primary score: token F1 against the reference answer. Secondary: ROUGE-L and the share of
  refusals.
- **Check first, on clapnq and fiqa:** `oracle` must beat `closed` with an interval above 0. If it does not, the
  score cannot see the value of a good passage, and question 3 is reported as unanswered.
- The number of turns is fixed from timing on clapnq and fiqa, taking whole conversations in order of a hash
  of their id, and recorded below before any cloud or govt answer is generated.
- Better answers are claimed only if `nrag` − `none` is at least +0.01 with an interval above 0.

## Amendments

None yet.
