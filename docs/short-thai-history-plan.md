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

- After the first scores: the search was split into parallel processes and the script got `--sets` and
  `--kinds`. Scoring did not change.
- After the first scores: one `context` message that is only a person's name was removed from the
  label file; the script still counts it as `context`.

## Results

**The rule harms.** On the primary test, one unrelated earlier message takes BM25 nDCG@10 from
0.088 to 0.003 (-0.086, 95% interval -0.113 to -0.060; the bar was -0.02). MIRACL agrees.

nDCG@10, messages that stand alone; the other columns are the change against the message alone:

| Set | Search | Message alone | + 1 random | + 2 random | + 1 similar | Worse / better (1 random) |
|---|---|---:|---:|---:|---:|---:|
| health (245) | bm25 | 0.088 | -0.086 [-0.113, -0.060] | -0.088 [-0.116, -0.062] | -0.069 [-0.095, -0.044] | 43 / 0 |
| health (245) | tfidf | 0.028 | -0.026 [-0.040, -0.013] | -0.026 [-0.042, -0.013] | -0.013 [-0.025, -0.002] | 19 / 1 |
| health (245) | index | 0.096 | -0.087 [-0.116, -0.060] | -0.093 [-0.122, -0.065] | -0.069 [-0.097, -0.043] | 41 / 0 |
| miracl (44) | bm25 | 0.206 | -0.184 [-0.264, -0.111] | -0.202 [-0.292, -0.121] | -0.106 [-0.184, -0.022] | 20 / 0 |
| miracl (44) | tfidf | 0.239 | -0.146 [-0.213, -0.082] | -0.193 [-0.272, -0.118] | -0.068 [-0.116, -0.023] | 19 / 1 |
| miracl (44) | index | 0.556 | -0.445 [-0.542, -0.350] | -0.513 [-0.618, -0.407] | -0.303 [-0.415, -0.195] | 35 / 0 |

`Index()` on the health posts finished after the rule was changed; its row is the old rule, like the rest.

Every number: `benchmarks/results/short_thai_bench.json`. 0.66% of the health posts and 1.19% of the MIRACL
questions fire on length alone, so the harm averaged over a whole set of first messages is small. The
share in real chat is unknown.

- **`context` messages (71, health):** 0.000 in BM25 and TF-IDF with and without history. The set cannot show a gain
  there: the right answer depends on a conversation we do not have.
- **Length (BM25, one random):** no shorter limit is safe on health. 8 characters or fewer -0.039 of
  0.042 (18 messages), 9-12 -0.094 of 0.099 (67), 13-15 -0.087 of 0.089 (160).
- **Length of the added text (not in the plan, health, BM25):** up to 20 characters 0.075 -> 0.058 (28
  draws), 21-40 0.097 -> 0.009 (139), over 40 almost 0. Health posts are longer than most chat
  messages, but MIRACL's earlier questions are short and lose as much.
- **Worst losses:** "สังฆทาน คืออะไร?" after a question about a BTS album, 1.00 -> 0.13 (mean of 5
  draws); "โปรตอน คืออะไร ?" 1.00 -> 0.15; "ปวดตรงไหล่" 1.00 -> 0.00.
- **Best gains, similar history only:** "ควอนตัม คืออะไร?" 0.00 -> 1.00, "ชอบปวดหัวบ่อยๆ" 0.00 -> 0.42.

What this does not say: how much the rule gains on real short follow-ups. A changed rule needs new
messages to be tested on, since these have now been read.

## The changed rule

A Thai message of up to 15 characters now gets history only when it consists of words that name
nothing (`lexicon.TH_VAGUE_WORDS`), ends in ล่ะ, holds a reference word or only acknowledges. The list
was written from grammar, not from the labels, but by the same author after reading these messages.

On the same messages, 0 of the 245 `alone` ones get history, so the loss is 0 by construction. This is a
check of the code, **not a test on unseen messages**, which has not been done. The cost shows too: only 7
of the 70 listed `context` messages still get history. "อันตรายไหมคะ", "ค่ารักษาเท่าไหร" and a bare
"สีดำ" are now searched alone.

The numbers under Results are of the old rule: run the script at commit `f4a7a6a` for them.
