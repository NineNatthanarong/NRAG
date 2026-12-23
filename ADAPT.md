# The NRAG method: clean a chat message before retrieval

People type to a chatbot the way they type to a person: "Hello! How do I reset my password? Thanks in advance 🙏". The greeting, thanks and emoji go into the search query, and in large amounts they lowered the scores of every retriever we tested. A follow-up such as "and how much is it?" doesn't say what it is about. NRAG handles the common forms of both with fixed rules, between the user's message and an existing embedder or keyword search.

It is a method, and it needs no package: the code below is short, standard library only and MIT-licensed. Copy it, or write it in the project's own language. The [nrag](https://github.com/NineNatthanarong/NRAG) library is the full reference implementation. Describes NRAG 0.4.0.

```text
"Hello! How do I reset my password? Thanks in advance 🙏"           ->  "How do I reset my password?"
"สวัสดีค่ะ อยากทราบว่าค่าส่งเท่าไหร่คะ ขอบคุณค่ะ"                          ->  "ค่าส่งเท่าไหร่"
"and how much is it?", after "What is the price of the iPhone 16?"  ->  "What is the price of the iPhone 16? and how much is it?"
"Hey Jude chords"                                                   ->  "Hey Jude chords"   (content: kept)
```

- **It fits** a RAG or search system where people type chat messages in English or Thai, most of all with keyword search or a small embedder.
- **It does not fit** short keyword queries, other languages without new word lists, or a system where an LLM already rewrites every message into a standalone query. It does not correct typos.

## The method in code

Four steps, in this order. Each block runs on its own with Python 3.10 or later and ends with its own checks.

### NRAG step 1: normalize text and stretched letters

```python
# NRAG method, compact form. Source: https://github.com/NineNatthanarong/NRAG (MIT)
import re
import unicodedata

# Common words with a real double letter: extend it for your domain. Any other stretch goes to one letter.
DOUBLED = set(
    """
    account address agree all apple application apply appointment approve arrive attach battery been bill book bottom
    business button call cannot cell class coffee collect comment connect cool correct different difficult door
    dress effect egg employee error express fee feed feel feet fill follow food football free full good happen happy
    hello immediate issue keep kill less letter look meet meeting message miss need offer office pass password pizza
    pool possible pretty process professional really recommend room school see seen sell session shell shipping
    shopping small soon sorry speed staff still street stress success suggest summer supplier supply support sweet
    tell tomorrow too tool traffic tree unless wall week well will wood worry wrapper yellow
    """.split()
)


def shorten(match):
    word = match.group()
    # Guard: a word that is only the run (yyyy), a size (xxxl) or a Roman numeral (xviii).
    if re.fullmatch(r"(?i)(.)\1*|x+[ls]|[ivxlcdm]+", word):
        return word
    one, two = (re.sub(r"([aeiouy])\1{2,}|([a-z])\2{3,}", keep, word, flags=re.I) for keep in (r"\1\2", r"\1\1\2\2"))
    return two if {two.lower(), two.lower().removesuffix("s")} & DOUBLED else one


def normalize(text):
    text = re.sub("[\u00ad\u200b\u200e\u200f\u2060\ufeff]", "", text)  # invisible characters
    # Full-width letters only. Guard: NFKC on the whole text turns 10⁶ into 106.
    text = re.sub("[\uff01-\uff5e]+", lambda m: unicodedata.normalize("NFKC", m.group()), text)
    text = re.sub("\u0e4d([\u0e48-\u0e4b]?)\u0e32", "\\1\u0e33", text)  # Thai sara am typed as two characters
    text = text.replace("\u0e40\u0e40", "\u0e41")  # two sara e typed for sara ae
    text = re.sub("([\u0e30\u0e32\u0e33\u0e40-\u0e46])\\1+", r"\1", text)  # Thai vowels never repeat
    text = re.sub("([\u0e01-\u0e2e])\\1{3,}", r"\1", text)
    # Guard: only whole Latin words, never part of a URL, #tag, @name, path or code with digits.
    text = re.sub(r"(?<![\w#@/.:])[A-Za-z]+(?![\w@/:]|\.\w)", shorten, text)
    return re.sub(r"\s+", " ", text).strip()


assert normalize("pleeease help, it is goooood") == "please help, it is good"
assert normalize("cofffffee for my accccount") == "coffee for my account"
assert normalize("ราคาเท่าไหร่ มากกกก") == "ราคาเท่าไหร่ มาก"
assert normalize("$4,000 for size xxxl, color #ffffff") == "$4,000 for size xxxl, color #ffffff"
```

### NRAG step 2: strip emoji and markup

```python
# NRAG method, compact form. Source: https://github.com/NineNatthanarong/NRAG (MIT)
import re

EMOJI = "[\U0001f000-\U0001faff\u2600-\u266c\u2670-\u2712\u2719-\u27bf\ufe0f]+"


def strip_markup(text):
    text = re.sub(r"(?<!\w)\*\*(?=\w)([^*]+)(?<=\S)\*\*(?!\w)", r"\1", text)  # **bold**, not 2**31
    # Guard: an emoji the message asks about is the question.
    if not re.search(r"(?i)\b(?:emojis?|icons?|symbols?|stickers?|mean(?:s|ing)?)\b|อีโมจิ|ไอคอน|หมายถึง|แปลว่า", text):
        text = re.sub(EMOJI, " ", text)
    return re.sub(r"\s+", " ", text).strip()


assert strip_markup("**Where** is my order 😭😭") == "Where is my order"
assert strip_markup("what does 🙏 mean") == "what does 🙏 mean"
```

### NRAG step 3: strip greetings and thanks, only by position

```python
# NRAG method, compact form. Source: https://github.com/NineNatthanarong/NRAG (MIT)
import re

# Start of the message, and only before punctuation or a word that opens a question.
OPENING = re.compile(
    r"(?i)^(?:hi|hello|hey|good (?:morning|afternoon|evening))(?:\s+(?:there|team|everyone))?"
    r"(?:[,.!]+(?=\s)(?!\s*world\b)|(?=\s+(?:how|what|where|when|why|who|which|can i|can you|could you)\b))\s*"
)
# End of the message, and only after a finished sentence.
CLOSING = re.compile(
    r"(?i)(?<=[.!?])\s+(?:many thanks|thanks|thank you|thx)"
    r"(?:\s+(?:so much|very much|a lot|in advance|again|for your (?:help|time)))?[\s.!]*$"
)
TH_POLITE = "(?:ครับผม|ครับ|ค่ะ|คะ|จ้า|จ้ะ)"
TH_OPENING = re.compile(
    f"^(?:(?:สวัสดี|หวัดดี){TH_POLITE}(?=\\s|$)\\s*)?"
    "(?:(?:อยากทราบว่า|อยากถามว่า|อยากรู้ว่า|รบกวนสอบถามว่า|ขอสอบถามว่า)\\s*)?"
)
TH_CLOSING = re.compile(f"\\s(?:ขอบคุณ)(?:มาก|ล่วงหน้า)?(?:นะ)?{TH_POLITE}[\\s.!]*$")
# End of a clause, attached to a Thai word: never the start of a longer word such as คะแนน.
TH_PARTICLE = re.compile(f"(?<=[\u0e01-\u0e4e])(?<![\u0e40-\u0e44])(?<!รา)(?<!โย){TH_POLITE}(?=[\\s,.!?]|$)")
# Guard: a question about the words themselves keeps them. A quote counts, the apostrophe in "what's" does not.
ABOUT_WORDS = re.compile(r"(?i)translat|how (?:do|would|to) .{0,8}(?:say|write|spell)|พูดว่า|แปลว่า|เรียกว่า|เขียนแบบไหน|เขียนยังไง|สะกด|[\"`“‘]|(?<![a-z0-9])'")


def strip_filler(text):
    if ABOUT_WORDS.search(text):
        return text
    out = TH_CLOSING.sub("", CLOSING.sub("", TH_OPENING.sub("", OPENING.sub("", text))))
    out = TH_PARTICLE.sub("", out).strip()
    return out if re.search(r"\w", out) else text  # Guard: never return an empty query.


assert strip_filler("Hello! How do I reset my password? Thanks in advance") == "How do I reset my password?"
assert strip_filler("Hi! What's my balance? Thanks in advance") == "What's my balance?"
assert strip_filler("สวัสดีค่ะ เขียนใบเคลมยังไงคะ ขอบคุณค่ะ") == "เขียนใบเคลมยังไง"
assert strip_filler("สวัสดีค่ะ อยากทราบว่าค่าส่งเท่าไหร่คะ ขอบคุณค่ะ") == "ค่าส่งเท่าไหร่"
for content in ("Hey Jude chords", "hello world in rust", "คะแนนสอบออกวันไหน", "how do you say thank you in Thai", "thanks!"):
    assert strip_filler(content) == content
```

### NRAG step 4: add history to follow-up questions, behind a gate

```python
# NRAG method, compact form. Source: https://github.com/NineNatthanarong/NRAG (MIT)
import re

POINTS_BACK = re.compile(r"(?i)^and\s|\b(?:what about|how about|that one|this one)\b")
PRONOUN = re.compile(r"(?i)\b(?:it|its|he|him|his|she|her|they|them|their|this|that|these|those)\b(?!-)")
MORE = re.compile(r"(?i)\b(?:else|other|another|besides|also)\b")
THE = re.compile(r"(?i)\bthe\b")  # "what about the price?", typed in lower case
TH_POINTS_BACK = re.compile("^แล้ว(?!แต่)|อันนั้น|อันนี้|ตัวนั้น|ตัวนี้|อันเดิม")
# A short Thai message of these words only names nothing to search for ("ราคาเท่าไหร่"). Add your users' own.
TH_VAGUE = re.compile(r"^(?:ราคา|แพง|เท่าไหร่|เท่าไร|กี่|วัน|บาท|อะไร|ยังไง|ทำไม|ที่ไหน|เมื่อไหร่|ไหม|มั้ย|บ้าง|มี|ได้|ไม่|ใช้|สี|ไซส์|\s)+$|ล่ะ$")
SMALL_TALK = re.compile(r"(?i)^(?:ok(?:ay)?|thanks|thank you|yes|no|ครับ|ค่ะ|โอเค|ขอบคุณ|[\s.,!])+$")


def is_follow_up(query):
    if re.search("[\u0e00-\u0e7f]", query):
        size = len(re.sub(r"\s", "", query))
        return bool(size <= 15 and TH_VAGUE.search(query) or size <= 40 and TH_POINTS_BACK.search(query))
    words = len(query.split())
    if words <= 8 and (PRONOUN.search(query) or (THE.search(query) and not re.search("[A-Z0-9]", query[1:]))):
        return True
    return words <= 12 and bool(POINTS_BACK.search(query) or MORE.search(query))


def add_history(query, earlier):
    """earlier: the user's previous messages after steps 1 to 3, oldest first, no assistant replies."""
    earlier = [turn for turn in earlier if turn and not SMALL_TALK.match(turn)]
    if not earlier or not is_follow_up(query):
        return query  # Guard: history added to a new question sends the search to the old topic.
    # The first message holds the topic; the latest holds what "it" points at.
    return " ".join(dict.fromkeys([earlier[0][:200], earlier[-1][:200], query]))


assert add_history("and for students?", ["Do you ship to Japan?", "How much is the premium plan?", "ok thanks"]) == (
    "Do you ship to Japan? How much is the premium plan? and for students?"
)
assert add_history("refund policy?", ["Do you ship to Japan?"]) == "refund policy?"
assert add_history("บัตรหายทำไง", ["ส่งไปญี่ปุ่นไหม"]) == "บัตรหายทำไง"
assert add_history("ราคาเท่าไหร่", ["มีสีดำไหม"]) == "มีสีดำไหม ราคาเท่าไหร่"
```

### NRAG optional step: expand abbreviations in place

```python
# NRAG method, compact form. Source: https://github.com/NineNatthanarong/NRAG (MIT)
import re


EVERYDAY = set("""a about all also am an and any are as at be been but by can could did do does for from had has
have he her him his how i if in into is it its many may me might more much my no nor not now of off on one or our
out per she should so than that the their them then there these they this those to too up us was we were what when
where which who whom whose why will with would you your""".split())


def expand(query, glossary):
    """Run between steps 3 and 4. The abbreviation stays, because documents may use either form."""
    full = {short.lower(): text for short, text in glossary.items() if text.lower() not in query.lower()}
    if not full:
        return query
    # Guard: whole Latin words only, never inside a URL, path, e-mail or hyphenated ID.
    keys = "|".join(re.escape(short) for short in sorted(full, key=len, reverse=True))
    pattern = rf"(?i)(?<![\w./@-])(?:{keys})(?![\w/@-]|\.\w)"

    def write_out(m):
        word = m.group()
        # Guard: "fix it" is not IT. A key that is also an everyday word must be typed as in the glossary,
        # except next to Thai, where "it" is hardly ever the English pronoun.
        if word.lower() in EVERYDAY and word not in glossary and not re.search("[\u0e00-\u0e7f]", query):
            return word
        return f"{word} ({full[word.lower()]})"

    return re.sub(pattern, write_out, query)


assert expand("how do I compute ROI?", {"ROI": "return on investment"}) == "how do I compute ROI (return on investment)?"
assert expand("see api/ROI.md", {"ROI": "return on investment"}) == "see api/ROI.md"
assert expand("can IT fix it", {"IT": "information technology"}) == "can IT (information technology) fix it"
```

### NRAG assembled: from chat message to search query

```python
# NRAG method, compact form. Uses normalize, strip_markup, strip_filler and add_history from steps 1 to 4.
def to_query(message, history=()):
    def clean(text):
        return strip_filler(strip_markup(normalize(text)))

    return add_history(clean(message), [clean(turn) for turn in history])


assert to_query("and how much is it? 🙏", ["Hi! What is the price of the iPhone 16?"]) == (
    "What is the price of the iPhone 16? and how much is it?"
)
# query = to_query(user_message, earlier_user_messages)
# hits = search(embed(query))        # the chat model still gets user_message, unchanged
```

### What the compact code gives, measured

nDCG@10, BM25, on queries with heavy synthetic chat noise. "Clean" is the original query with no noise added.

| Dataset | Noisy message | Compact code | nrag library | Clean |
|---|---|---|---|---|
| scifact | 0.592 | 0.649 | 0.654 | 0.662 |
| nfcorpus | 0.109 | 0.274 | 0.274 | 0.304 |
| fiqa | 0.170 | 0.219 | 0.219 | 0.232 |
| MIRACL-th (Thai) | 0.272 | 0.468 | 0.494 | 0.546 |
| TopiOCQA follow-ups | 0.145 without history | 0.254 | 0.256 | |

- **Clean queries** scored the same with and without the compact code on all four datasets.
- **A new question** sent with unrelated history can still pass the gate. The library loses up to 0.013 that way; the compact code was not measured on it.
- **At medium noise** the BM25 gain is smaller: +0.006 to +0.055.
- **Limits:** the noise is generated. The library's rules, which this code condenses, were tuned while watching these numbers and on the TopiOCQA conversations, so read the results as in-sample. On conversations the history rule had not seen, the library's gain was much smaller ([step 2](#step-2-choose-the-rules)). The compact code was run with BM25 and TF-IDF only.
- **Reproduce:** `benchmarks/compact.py` runs these exact code blocks.

The library was also measured with six embedders: +6% to +25% nDCG@10 under heavy noise in English, depending on the embedder. See the [README](https://github.com/NineNatthanarong/NRAG#results).

### What the compact code leaves to the full rules

- Openers such as "Dear support team," and sign-offs such as "Please advise."
- HTML tags, headings and strikethrough
- Thai digits, playful Thai spellings, and most Thai openers
- Abbreviations written in Thai, history for a bare "ok", and cutting a long earlier turn at a space
- Quoted text: a message that contains a quote or backtick keeps all its filler (an apostrophe inside a word, as in "what's", is not a quote)
- Most of the library's 677 words with a real double letter: a stretched word outside the short list goes to one letter
- Four titles that open like a greeting lose it, as they do in the library: "Hello, Dolly! soundtrack" becomes "Dolly! soundtrack"

It leaves the other 320 look-alike phrases in `tests/data/hazards.json` intact.

## Adapt NRAG to an existing system

Steps for a coding agent working in someone else's project, and for the people reviewing its work.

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

- **Rules 1 to 3 together:** +6% to +37% under heavy chat noise, depending on the retriever (8 tested, mean of three English datasets). The noise is synthetic. At medium noise, +1% to +6%, and in 6 of 30 tests the confidence interval includes zero. On clean queries the mean moves by at most 0.0007. On long posts from two real Thai sites, cleaning moved it by −0.002 to +0.005. Keyword search and small embedders gain most; large LLM-based embedders gain least.
- **Rule 5:** +59% to +119% on English questions that come after an earlier one (2,309 TopiOCQA turns). This is in-sample: the rule was developed on those conversations. On 339 follow-ups from conversations it had not seen (MTRAG, BM25), the library went from 0.218 to 0.235, +0.018 [−0.002, +0.039], so a gain is not shown there; adding the previous message when there is a pronoun gave 0.228. Measure this rule on the project's own conversations before keeping it. On TopiOCQA, 3% to 7% of these questions lost a relevant result from the top 3; the worst cases we read were changes of topic. An unrelated new question sent with history loses up to 0.013.
- **Rule 4:** no retrieval measurement.

Done when each rule is marked use or skip, with the reason taken from step 1.

## Step 3: Bring the code in

Take the first route that covers the rules chosen in step 2:

1. **Write it from this page.** Copy the blocks in [The method in code](#the-method-in-code), or rewrite them in the project's language. Add word lists for the greetings and languages its users really type.
2. **Take the full rules.** For Python 3.10 or later, put `nrag/cleaner.py`, `nrag/rules.py` and `nrag/lexicon.py` in one package folder. They import only each other and the standard library, and behave exactly like the library: call `to_query(text, history=..., glossary=...)`. For another language, port them with the [rule map](#rule-map) and [porting notes](#porting-notes), one rule at a time, running its cases before starting the next.
3. **Install the package.** `pip install nrag`, where the project accepts the dependency.

For route 2, clone the source into a temporary folder outside the project: `git clone --depth 1 https://github.com/NineNatthanarong/NRAG`. Without git, download files with `curl` from `https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/<path>`. Web-page readers may summarise or cut a file, and the regexes and Thai strings must arrive byte for byte. `nrag/rules.py` and `nrag/lexicon.py` are about 1,000 lines each: read them in parts, to the end. The comments beside each regex say which real message forced it.

For routes 1 and 2:

- Name the source next to the code: "NRAG method, https://github.com/NineNatthanarong/NRAG", with the commit it came from.
- The MIT licence requires its copyright and permission notice (`LICENSE`) to stay with copies of substantial portions. `nrag/_snowball.py` carries its own BSD-3-Clause notice in the file.

## Step 4: Wire it in

- Search with the cleaned text. Keep the original message for the chat model, the interface and the logs.
- If the embedder needs a prefix (`"query: "`), add it after cleaning.
- `history` is the earlier user messages, oldest first, without assistant replies.
- Rules 2 to 5 are for queries only, so existing document vectors stay valid. Rule 1 may also run on documents (`to_document`), per chunk and after chunking because it collapses newlines. That means re-embedding them, and on corpora that were already clean it changed nothing measurable.

## Step 5: Check it

1. **Cases.** [`tests/data/adapt_cases.json`](https://raw.githubusercontent.com/NineNatthanarong/NRAG/main/tests/data/adapt_cases.json) is a list of `{"rule", "call", "text", "history"?, "glossary"?, "expected"}`, where `call` is `to_query` or `to_document`. Expected values are NRAG's own output. `to_query` cases go through the whole pipeline, so where you skipped a rule, a case that also needs it can differ: explain each difference. The compact code matches 65 of the 75 cases; [this list](#what-the-compact-code-leaves-to-the-full-rules) explains the rest.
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
| 4 | `rules.make_glossary` | the project's own, `lexicon.EN_EVERYDAY_WORDS` |
| 5 | `rules.needs_history`, `rules.opens_topic`, `rules.is_ack` | `lexicon.EN_REF_MARKERS`, `lexicon.EN_PRONOUNS`, `lexicon.EN_FUNCTION_WORDS`, `lexicon.TH_REF_MARKERS`, `lexicon.TH_VAGUE_WORDS`, `lexicon.ACKS` |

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
| Word families and one-slip misspellings | `nrag/_variants.py` | English words no document has, and forms a stemmer leaves apart |
| Thai words plus character bigrams | `retrieve._thai` | Thai has no spaces; dictionary words need pythainlp |
| Title and answer-type boosts | `retrieve.Index._thai_ranking` | Thai questions, when documents have titles |
| Less weight for character bigrams in long messages | `retrieve.Index._thai_ranking` | long Thai posts: 0.116 to 0.259 nDCG@10 on a web forum, with the other changes since 0.4.0 |

As a whole it beats BM25 on plain words on all four test sets, and every embedder tested beats it on at least one: see the [table in the README](https://github.com/NineNatthanarong/NRAG#search-without-an-embedder). If the project's embedder already finds more than this on its own data, skip this section. To copy it in Python, take `nrag/retrieve.py`, `nrag/_snowball.py` and `nrag/_variants.py` as well. The endings in `_variants.py` come from WordNet 3.0: keep the notice at the top of the file.
