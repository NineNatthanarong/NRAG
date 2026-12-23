# Plan: does the 15-character Thai history rule hurt a short message that stands on its own?

Written 2026-12-23, before any retrieval score was computed. The messages were listed, counted
and labelled first, without scores. Changes after this point go in "Amendments".

## Question

`needs_history` treats a Thai message of 15 characters or less (spaces not counted) as a
follow-up even with no reference word in it, so "บัตรหายทำไง" is searched together with the
previous question. What does that cost when the message already says what it is about?

This measures the cost only. No Thai conversations with relevance labels are at hand, so the
gain on real short follow-ups ("ราคาเท่าไหร่คะ") is not measured, and a harm found here is not
by itself a reason to remove the rule.

## Frozen inputs

- NRAG: commit `fd5eb38` (`main` after PR 13). PR 14 changes sizes and the glossary, not this rule.
- Script: `benchmarks/short_thai_bench.py`. Labels: `benchmarks/data/short_thai_labels.tsv`.
- Data already on the machine:

| Set | Messages | Fire on length alone | Documents | Relevant |
|---|---|---:|---|---|
| health: ask-a-doctor posts of honestdocs.co and hd.co.th (clips/mqa, Thai CQA) | real user posts | 316 | every answer of 40+ characters | the post's own answers |
| miracl: MIRACL-th train + dev | Wikipedia questions written by annotators | about 44 | their judged passages + 50,000 sampled ones | human judgments |

WebFAQ Thai was the first idea. It is a 690 MB download that has not been approved yet. It has
several questions per page, so it could give a more natural previous question; see "Limits".

## Labels (health)

One label per message, given by Claude from the text alone, before any score:

- `alone` (245): names a symptom, illness, treatment, drug, service or other subject to search
  for, also as a bare topic ("โรคไต").
- `context` (71): names none ("อันตรายไหมคะ", "ราคาเท่าไหร่คะ"), or is a greeting, a thank-you, a
  reference to a picture, or noise.

The MIRACL messages are all complete questions.

## Arms

- `none`: `to_query(message)`.
- `random1`: one earlier message, drawn at random from the same set (a user who changes the
  subject). Mean of 5 seeded draws per message.
- `random2`: two earlier messages; the later one is the same as in `random1`.
- `near1`: one earlier message, the most similar other post by BM25 (a user who stays on the
  subject). A favourable case for the rule.

An earlier message that is only filler, or repeats the message, is skipped. Every fired query is
asserted to differ from `none`.

## Scoring

BM25 (`benchmarks/lexical.py`) is primary; TF-IDF and `nrag.retrieve.Index` (with pythainlp) are
secondary. nDCG@10 is primary; Recall@10 and Hit@5 secondary. 95% intervals: 10,000 bootstrap
resamples of messages, seed 0. The two sets are never pooled.

## Decision

On `random1` minus `none`, BM25, nDCG@10, `alone` messages of health:

| Result | Needed |
|---|---|
| Harms | at most -0.02, interval below 0 |
| Safe | interval entirely above -0.02 |
| Not shown | anything else |

The same test on miracl says whether it holds on a second kind of text. Reported whatever the
outcome: `near1` and `random2`, messages that moved by 0.1 or more either way, the worst losses
with their queries, the `context` messages, and the result by message length (8 or fewer, 9-12,
13-15).

## Limits

- The history is put together, not a real conversation; `random1` and `near1` bracket it.
- A post's own answers are the only ones marked relevant in health, so a good answer from another
  post counts as a miss and all scores there are low.
- How often short messages stand alone in real chat is unknown. The share here is of first posts.

## Amendments

None yet.
