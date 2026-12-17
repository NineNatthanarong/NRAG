"""nrag.retrieve: BM25 index searched with to_query, no model."""

from __future__ import annotations

import math
from array import array
from collections import Counter
from itertools import accumulate

import pytest

from nrag import retrieve as R
from nrag import to_query
from nrag.retrieve import Index, Session

# Snowball English 3.2.1 (what the vendored file is); checked against the package on 108k
# corpus words in scratch/exp/lex/t7_stemcheck.py
STEMS = {
    "caresses": "caress",
    "ponies": "poni",
    "running": "run",
    "generously": "generous",
    "communication": "communic",
    "generalization": "general",
    "skies": "sky",
    "news": "news",
    "dying": "die",
    "ugly": "ugli",
    "early": "earli",
    "only": "onli",
    "atlas": "atlas",
    "past": "past",
    "pasted": "paste",
    "hopping": "hop",
    "controlled": "control",
    "relational": "relat",
    "conditional": "condit",
    "hesitancy": "hesit",
    "vietnamization": "vietnam",
    "decisiveness": "decis",
    "hopefulness": "hope",
    "sensibility": "sensibl",
    "electricity": "electr",
    "homologous": "homolog",
    "proteins": "protein",
    "diabetes": "diabet",
    "studies": "studi",
}


def test_stemmer_is_snowball_english():
    assert {w: R._stem(w) for w in STEMS} == STEMS


def test_terms_drop_stopwords_and_stem_but_grams_pad_words():
    assert R._terms("The Cats are running") == ["cat", "run"]
    assert R._grams("the cat is ok") == ["#cat", "cat#", "#ok#"]
    assert R._grams("ราคา ok") == ["#ok#"]


def test_thai_without_pythainlp_is_character_bigrams(monkeypatch):
    monkeypatch.setattr(R, "_thai_segmenter", lambda: None)
    assert R._terms("ราคา API") == ["รา", "าค", "คา", "api"]
    assert R._terms("ก") == ["ก"]


def test_thai_with_pythainlp_adds_dictionary_words():
    pytest.importorskip("pythainlp")
    assert R._terms("ราคาน้ำมันวันนี้")[:4] == ["ราคา", "น้ำมัน", "วันนี้", "รา"]


DOCS = [
    "the cat sat on the mat",
    "a dog sat on a log",
    "cats and dogs and cats",
    "mat mat mat weaving",
    "",
    "stock markets fell sharply",
]


def test_bm25_matches_the_formula():
    ix = Index()
    ix.add(DOCS, list(range(len(DOCS))))
    f = ix._words
    toks = [R._terms(d) for d in DOCS]
    avgdl = sum(map(len, toks)) / len(toks)
    q = f.query("cat mat")
    got, hit = f.bm25(q)
    for d, t in enumerate(toks):
        want = 0.0
        for term in ("cat", "mat"):
            tf = Counter(t)[term]
            df = sum(term in x for x in toks)
            idf = math.log1p((len(toks) - df + 0.5) / (df + 0.5))
            want += idf * tf * (R.K1 + 1) / (tf + R.K1 * (1 - R.B + R.B * len(t) / avgdl))
        assert got[d] == pytest.approx(want)
    assert hit == {0, 2, 3}


def test_search_ranks_ids_best_first_and_stops_at_k():
    ix = Index()
    ix.add(DOCS, ["a", "b", "c", "d", "e", "f"])
    hits = ix.search("Hey, where did the cat sit?", k=2)
    assert [i for i, _ in hits] == ["c", "a"]  # "cats" twice beats "cat" once
    assert hits[0][1] > hits[1][1]
    assert ix.search("cat", k=0) == []


def test_nothing_to_find_gives_nothing():
    assert Index().search("cat") == []
    ix = Index()
    ix.add(DOCS, list(range(len(DOCS))))
    assert ix.search("") == []
    assert ix.search("zzzz qqqq") == []


def test_character_grams_survive_a_typo():
    ix = Index()
    ix.add(["training plan for a marathon", "stock markets fell"], [1, 2])
    assert ix.search("marathn training")[0][0] == 1
    assert ix.search("marathn")[0][0] == 1  # no word matches; the 4-grams still do


def test_history_reaches_to_query():
    ix = Index()
    ix.add(["solar panels cost about 300 dollars each", "a dog sat on a log"], ["solar", "dog"])
    assert ix.search("how much does it cost?") == ix.search("cost")
    hits = ix.search("how much does it cost?", history=["Tell me about solar panels"])
    assert hits[0][0] == "solar"


def test_add_after_search_updates_the_statistics():
    ix = Index()
    ix.add(["the cat sat"], ["a"])
    assert [i for i, _ in ix.search("dog")] == []
    ix.add(["the dog barked", "a dog and a cat"], ["b", "c"])
    assert len(ix) == 3
    assert {i for i, _ in ix.search("dog")} == {"b", "c"}


def test_bad_input_adds_nothing():
    ix = Index()
    with pytest.raises(ValueError):
        ix.add(["a", "b"], ["x"])
    with pytest.raises(TypeError):
        ix.add(["fine", None], ["x", "y"])  # type: ignore[list-item]
    assert len(ix) == 0

    class Bad:
        def __bool__(self):
            raise TypeError("no truth value")

    with pytest.raises(TypeError):
        ix.add(["fine", "also fine"], ["x", "y"], lead=[True, Bad()])  # type: ignore[list-item]
    assert len(ix) == len(ix._title_of) == len(ix._flags) == len(ix._words.dl) == 0
    with pytest.raises(TypeError):
        ix.search(None)  # type: ignore[arg-type]


def test_documents_go_through_to_document():
    ix = Index()
    ix.add(["ｆｕｌｌｗｉｄｔｈ text"], ["x"])  # NFKC on the doc side, as on the query side
    assert ix.search("fullwidth")[0][0] == "x"


def test_thai_query_uses_the_title_boost(monkeypatch):
    monkeypatch.setattr(R, "_thai_segmenter", lambda: None)
    ix = Index()
    ix.add(["ค่าธรรมเนียมรายปี", "ค่าธรรมเนียมรายปี"], ["body", "title"], titles=["", "ค่าธรรมเนียม"])
    hits = ix.search("ค่าธรรมเนียม")
    assert [i for i, _ in hits] == ["title", "body"]


def test_k1_and_b_reach_bm25():
    ix = Index(k1=1.5, b=0.0)
    ix.add(DOCS, list(range(len(DOCS))))
    f = ix._words
    toks = [R._terms(d) for d in DOCS]
    q = f.query("cat")
    got, _ = ix._words.bm25(q, ix._k1, ix._b)
    df = sum("cat" in t for t in toks)
    idf = math.log1p((len(toks) - df + 0.5) / (df + 0.5))
    for d, t in enumerate(toks):
        tf = Counter(t)["cat"]
        assert got[d] == pytest.approx(idf * tf * 2.5 / (tf + 1.5) if tf else 0.0)


@pytest.mark.parametrize(
    ("k1", "b"), [(-0.1, 0.75), (0.9, 1.5), (0.9, -0.1), (float("nan"), 0.5), (float("inf"), 0.75)]
)
def test_bad_settings_are_refused(k1, b):
    with pytest.raises(ValueError):
        Index(k1=k1, b=b)


def test_without_fusion_one_bm25_run_ranks_and_scores():
    ix = Index(fusion=False)
    ix.add(DOCS, ["a", "b", "c", "d", "e", "f"])
    hits = ix.search("Hey, where did the cat sit?", k=2)
    assert [i for i, _ in hits] == ["c", "a"]
    q = ix._words.query(to_query("Hey, where did the cat sit?"))
    acc, _ = ix._words.bm25(q)
    assert hits[0][1] == pytest.approx(acc[2])
    assert ix._grams.dl == array("i")  # no character grams kept
    assert ix._words.fwd is None
    assert ix.search("marathn") == []  # so no rescue for a typo


# what newmm makes of these runs, so the Thai rules are tested without pythainlp
SEG = {
    "เมืองหลวงของญี่ปุ่นคืออะไร": ["เมืองหลวง", "ของ", "ญี่ปุ่น", "คือ", "อะไร"],
    "เมืองหลวงของญี่ปุ่น": ["เมืองหลวง", "ของ", "ญี่ปุ่น"],  # the same, question words out
    "จังหวัดเชียงใหม่มีกี่อำเภอ": ["จังหวัด", "เชียงใหม่", "มี", "กี่", "อำเภอ"],
    "จ็อบส์เกิดที่ไหน": ["จ็อบส์", "เกิด", "ที่ไหน"],
    "สร้างเมื่อไหร่": ["สร้าง", "เมื่อไหร่"],
}


@pytest.fixture
def seg(monkeypatch):
    monkeypatch.setattr(R, "_thai_segmenter", lambda: lambda run, **_: SEG.get(run, [run]))


def _flat(query):
    toks = R._tokens(query)
    return "".join(toks), set(accumulate(map(len, toks), initial=0))


def test_title_rule_matches_whole_words_only(seg):
    assert not R._title_in("มือ", *_flat("เมืองหลวงของญี่ปุ่นคืออะไร"))
    assert not R._title_in("วัด", *_flat("จังหวัดเชียงใหม่มีกี่อำเภอ"))
    assert R._title_in("เชียงใหม่", *_flat("จังหวัดเชียงใหม่มีกี่อำเภอ"))
    assert R._title_in("ญี่ปุ่น (ประเทศ)", *_flat("เมืองหลวงของญี่ปุ่นคืออะไร"))
    assert R._title_in("สตีฟ จ็อบส์", *_flat("สตีฟ จ็อบส์เกิดที่ไหน"))  # spaces dropped
    assert not R._title_in("มี", *_flat("จังหวัดเชียงใหม่มีกี่อำเภอ"))  # shorter than TQ_MIN


def test_title_in_query_adds_a_fraction_of_the_best_score(seg, monkeypatch):
    ix = Index()
    ix.add(["อำเภอ", "อำเภอ"], ["cm", "wat"], titles=["เชียงใหม่", "วัด"])
    query = "จังหวัดเชียงใหม่มีกี่อำเภอ"
    hits, w = dict(ix.search(query)), R.TQ_W
    monkeypatch.setattr(R, "TQ_W", 0.0)
    plain = dict(ix.search(query))
    assert hits["cm"] == pytest.approx(plain["cm"] + w * max(plain.values()))
    assert hits["wat"] == plain["wat"]  # "วัด" is only part of "จังหวัด"


DATED = ["สร้าง ปี", "สร้าง ปี 2550"]  # the dated one is longer: BM25 puts it second


def test_answer_type_lifts_documents_with_the_kind_of_answer(seg):
    ix = Index()
    ix.add(DATED, ["plain", "dated"], titles=["ก", "ข"])
    assert [i for i, _ in ix.search("สร้างเมื่อไหร่")] == ["dated", "plain"]  # when: a year
    assert [i for i, _ in ix.search("สร้าง ปี กี่")] == ["dated", "plain"]  # how many: a digit
    assert [i for i, _ in ix.search("สร้าง ปี")] == ["plain", "dated"]  # asks for neither
    assert [i for i, _ in ix.search("สร้าง ปี เกี่ยวกับ")] == ["plain", "dated"]  # กี่ in เกี่ยว


def test_without_titles_no_title_rules(seg):
    ix = Index()
    ix.add(DATED, ["plain", "dated"])
    hits = ix.search("สร้างเมื่อไหร่")
    assert [i for i, _ in hits] == ["plain", "dated"]
    acc, _ = ix._words.bm25(ix._words.query(R._strip_qwords("สร้างเมื่อไหร่")), R.TH_K1, R.B)
    assert [s for _, s in hits] == [acc[0], acc[1]]  # plain BM25 with k1 TH_K1


def test_lead_prior_is_opt_in():
    ix, plain = Index(), Index()
    ix.add(["สร้าง ปี", "สร้าง ปี"], ["a", "b"], lead=[False, True])
    plain.add(["สร้าง ปี", "สร้าง ปี"], ["a", "b"])
    assert ix.search("สร้าง") == plain.search("สร้าง")  # flags alone change nothing
    hits = ix.search("สร้าง", lead_prior=0.1)
    assert [i for i, _ in hits] == ["b", "a"]
    assert hits[0][1] == pytest.approx(1.1 * hits[1][1])
    en = Index()
    en.add(["build a house", "build a road"], ["house", "road"], lead=[False, True])
    assert en.search("build", lead_prior=0.1) == en.search("build")  # no Thai, no lead prior
    for bad in (float("nan"), float("inf"), -0.1):
        with pytest.raises(ValueError):
            ix.search("สร้าง", lead_prior=bad)
    with pytest.raises(ValueError):
        ix.add(["x"], ["x"], lead=[True, False])


def test_question_words_are_left_out_of_bm25(seg):
    terms = R._terms(R._strip_qwords("เมืองหลวงของญี่ปุ่นคืออะไร"))
    assert "เมืองหลวง" in terms and "คือ" not in terms and "อะไร" not in terms
    ix = Index()
    ix.add(["อะไร"], ["x"])
    assert ix.search("อะไร")[0][0] == "x"  # nothing but question words: kept after all


def test_without_pythainlp_thai_runs_are_whole_tokens(monkeypatch):
    monkeypatch.setattr(R, "_thai_segmenter", lambda: None)
    query = "จังหวัดเชียงใหม่มีกี่อำเภอ"
    assert R._strip_qwords(query) == query  # cannot tell a question word from a part of one
    assert R._tokens("จังหวัดเชียงใหม่ มีกี่อำเภอ?") == ["จังหวัดเชียงใหม่", "มีกี่อำเภอ", "?"]
    assert not R._title_in("เชียงใหม่", *_flat(query))
    assert R._title_in("จังหวัดเชียงใหม่", *_flat("จังหวัดเชียงใหม่ มีกี่อำเภอ"))


def test_title_rule_with_pythainlp():
    pytest.importorskip("pythainlp")
    assert not R._title_in("มือ", *_flat("เมืองหลวงของญี่ปุ่นคืออะไร"))
    assert R._title_in("ญี่ปุ่น", *_flat("เมืองหลวงของญี่ปุ่นคืออะไร"))


def test_explicit_k1_applies_to_thai_too(monkeypatch):
    monkeypatch.setattr(R, "_thai_segmenter", lambda: None)
    ix = Index(k1=1.2)
    ix.add(DATED, ["plain", "dated"])
    acc, _ = ix._words.bm25(ix._words.query("สร้าง"), 1.2, R.B)
    assert [s for _, s in ix.search("สร้าง")] == [acc[0], acc[1]]


@pytest.mark.parametrize("fusion", [True, False])
def test_session_repeats_a_follow_up_and_adds_the_last_best_title(monkeypatch, fusion):
    ix = Index(fusion=fusion)
    ix.add(
        ["a song by Dido from 1998", "solar panels cost 300 dollars"],
        ["song", "solar"],
        titles=["Thank You", ""],
    )
    texts: list[str] = []
    rank = ix._rank
    monkeypatch.setattr(ix, "_rank", lambda text, k, *a: (texts.append(text), rank(text, k, *a))[1])
    chat = Session(ix)
    first, follow = "Tell me about the song by Dido", "who produced it?"
    assert chat.search(first)[0][0] == "song"
    chat.search(follow)
    carried, alone = to_query(follow, history=[first]), to_query(follow)
    assert carried != alone  # the history rule fired
    assert texts[-1] == f"{carried} {alone} thank you"  # as is: to_query would drop the title
    assert to_query(texts[-1]) != texts[-1]
    assert chat.search("solar panels cost") == ix.search("solar panels cost")  # nothing carried


@pytest.mark.parametrize("fusion", [True, False])
def test_session_without_titles_is_search_with_the_earlier_messages(fusion):
    ix = Index(fusion=fusion)
    ix.add(DOCS, ["a", "b", "c", "d", "e", "f"])
    chat, said = Session(ix), []
    for message in ["where did the cat sit?", "and the dog?", "what about it?", "stock markets"]:
        assert chat.search(message, k=3) == ix.search(message, k=3, history=said)
        said.append(message)


def test_session_reset_forgets_and_bad_input_keeps_nothing():
    ix = Index(fusion=False)  # BM25 scores show what was searched
    ix.add(
        ["solar panels cost about 300 dollars each", "a dog sat on a log"],
        ["solar", "dog"],
        titles=["Solar power", "Dogs"],
    )
    first, follow = "Tell me about solar panels", "how much does it cost?"
    chat, fresh = Session(ix), Session(ix)
    for s in (chat, fresh):
        s.search(first)
    with pytest.raises(TypeError):
        chat.search(None)  # type: ignore[arg-type]
    hits = chat.search(follow)
    assert hits == fresh.search(follow) != ix.search(follow, history=[first])  # title carried
    chat.reset()
    assert chat.search(follow) == ix.search(follow)


@pytest.mark.parametrize(("between", "k"), [("zzzqqq", 10), ("Tell me about solar panels", 0)])
def test_session_carries_no_title_after_a_search_with_no_hits(between, k):
    ix = Index(fusion=False)
    ix.add(["solar panels cost about 300 dollars each"], ["solar"], titles=["Solar power"])
    first, follow = "Tell me about solar panels", "how much does it cost?"
    chat = Session(ix)
    assert chat.search(first)
    assert chat.search(between, k=k) == []
    said = [first, between]
    assert to_query(follow, history=said) != to_query(follow)  # the history rule fires
    assert chat.search(follow) == ix.search(follow, history=said)  # but no title is added
