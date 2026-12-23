"""embed_all's disk cache and retries, with a fake OpenRouter client (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
httpx = pytest.importorskip("httpx")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import bench_common  # noqa: E402
from bench_common import embed_all, embed_texts  # noqa: E402


def vec(t):
    return [float(len(t)), float(sum(map(ord, t)) % 101), 1.0]


class Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._payload, self.headers = status, payload, headers or {}
        self.text = str(payload)

    def json(self):
        return self._payload


class Fake:
    """Stands in for httpx.Client. ``script`` holds canned responses consumed first (a
    callable gets the request headers; an exception is raised); ``fail_after`` makes the
    n-th call raise KeyboardInterrupt (a Ctrl-C mid-run)."""

    calls = 0
    fail_after = None
    script: list = []
    headers: dict = {}
    usage: dict | None = None

    def __init__(self, *a, **k):
        pass

    def post(self, url, headers=None, json=None):
        Fake.calls += 1
        Fake.headers = headers
        if Fake.fail_after is not None and Fake.calls > Fake.fail_after:
            raise KeyboardInterrupt
        if Fake.script:
            item = Fake.script.pop(0)
            item = item(headers) if callable(item) else item
            if isinstance(item, BaseException):
                raise item
            return item
        return Resp(
            200, {"data": [{"embedding": vec(t)} for t in json["input"]], "usage": Fake.usage}
        )

    def close(self):
        pass


@pytest.fixture
def fake(monkeypatch):
    Fake.calls, Fake.fail_after, Fake.script = 0, None, []
    Fake.usage = {"cost": 0.01, "prompt_tokens": 5}
    monkeypatch.setattr(httpx, "Client", Fake)
    sleeps = []
    monkeypatch.setattr(bench_common.time, "sleep", sleeps.append)
    Fake.sleeps = sleeps
    return Fake


def run(tmp_path, texts, kind="q", cost_cap=5.0):
    return embed_all(
        "m/x", texts, key="k", cache=tmp_path, dataset="d", cost_cap=cost_cap, kind=kind, batch=2
    )


def test_interrupted_reembed_never_serves_the_old_matrix(tmp_path, fake):
    a = [f"a{i}" for i in range(6)]
    b = [f"bb{i}" for i in range(6)]  # same count, new texts (a new cleaner version)
    run(tmp_path, a)
    fake.fail_after = fake.calls + 1  # the re-embed dies after its first batch
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, b)
    fake.fail_after = None
    mat, _ = run(tmp_path, b)
    assert mat.tolist() == [vec(t) for t in b]


def test_resume_ignores_shards_of_other_kinds(tmp_path, fake):
    fake.fail_after = fake.calls + 1  # an interrupted smoke run leaves a shard behind
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, ["s0", "s1", "s2", "s3"], kind="corpus_d2")
    texts = [f"t{i}" for i in range(6)]
    fake.fail_after = fake.calls + 1  # then the full run is interrupted too
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, texts, kind="corpus")
    fake.fail_after = None
    mat, _ = run(tmp_path, texts, kind="corpus")
    assert mat.tolist() == [vec(t) for t in texts]


def test_cost_cap_counts_only_this_runs_spend(tmp_path, fake):
    texts = [f"t{i}" for i in range(6)]  # 3 batches at $0.01
    fake.fail_after = fake.calls + 2
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, texts)
    fake.fail_after = None
    _, meta = run(tmp_path, texts, cost_cap=0.015)  # one batch left: $0.01 fits the cap
    assert meta["fresh_cost"] == pytest.approx(0.01)


def test_client_errors_fail_fast(tmp_path, fake):
    fake.script = [Resp(401, {"error": "bad key"})]
    with pytest.raises(RuntimeError, match="401"):
        run(tmp_path, ["a", "b"])
    assert fake.sleeps == []


def test_transient_errors_are_retried(tmp_path, fake):
    fake.script = [
        Resp(503),
        Resp(200, {"unexpected": True}),
        Resp(429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}),
    ]
    mat, _ = run(tmp_path, ["a", "b"])
    assert mat.tolist() == [vec("a"), vec("b")] and len(fake.sleeps) == 3


def test_identical_strings_share_one_vector(tmp_path, fake):
    known: dict = {}
    raw, _ = embed_texts(
        "m/x",
        ["x", "y", "x"],
        known,
        key="k",
        cache=tmp_path,
        dataset="d",
        kind="q_raw",
        cost_cap=5.0,
    )
    calls = fake.calls
    clean, fresh = embed_texts(
        "m/x",
        ["x", "zz"],
        known,
        key="k",
        cache=tmp_path,
        dataset="d",
        kind="q_clean_raw",
        cost_cap=5.0,
    )
    assert (clean[0] == raw[0]).all() and clean[1].tolist() == vec("zz")
    assert fake.calls == calls + 1 and fresh == pytest.approx(0.01)


KEY = "sk-or-v1-0123SECRET4567"


@pytest.mark.parametrize("pad", [" ", "\r", "\r\n"])
@pytest.mark.parametrize(
    "error",
    [
        # a transport error that quotes the Authorization header it was given: retried
        lambda h: httpx.ConnectError(f"refused, headers={h!r}"),
        # h11's own complaint about a header value: our request is malformed, no retry helps
        lambda h: httpx.LocalProtocolError(f"Illegal header value {h['Authorization'].encode()!r}"),
        # a server that echoes the key in its error body
        lambda h: Resp(401, {"error": f"invalid key {h['Authorization']}"}),
    ],
)
def test_the_api_key_never_reaches_any_output(tmp_path, fake, capsys, pad, error):
    import traceback

    fake.script = [error] * bench_common.MAX_RETRIES
    with pytest.raises(RuntimeError) as exc:
        embed_all("m/x", ["a"], key=KEY + pad, cache=tmp_path, dataset="d", cost_cap=5.0)
    out = capsys.readouterr()
    shown = out.out + out.err + "".join(traceback.format_exception(exc.value))
    assert KEY not in shown and "SECRET" not in shown
    assert fake.headers["Authorization"] == f"Bearer {KEY}"  # stray whitespace/CR stripped


def test_a_malformed_request_fails_fast(tmp_path, fake):
    fake.script = [httpx.LocalProtocolError("Illegal header value b'Bearer x'")]
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        run(tmp_path, ["a", "b"])
    assert fake.calls == 1 and fake.sleeps == []


def test_a_non_ascii_key_gets_the_friendly_error(tmp_path, fake, capsys):
    import traceback

    # httpx encodes header values as ASCII while it builds the request
    fake.script = [lambda h: httpx.Request("POST", bench_common.API_URL, headers=h)]
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY") as exc:
        embed_all("m/x", ["a"], key=KEY + "\u0e01", cache=tmp_path, dataset="d", cost_cap=5.0)
    out = capsys.readouterr()
    assert KEY not in out.out + out.err + "".join(traceback.format_exception(exc.value))
    assert fake.calls == 1 and fake.sleeps == []


def test_remote_protocol_errors_are_still_retried(tmp_path, fake):
    fake.script = [httpx.RemoteProtocolError("peer closed connection")]
    mat, _ = run(tmp_path, ["a", "b"])
    assert mat.tolist() == [vec("a"), vec("b")] and len(fake.sleeps) == 1


@pytest.mark.parametrize("model", ["openai/text-embedding-3-small", "m/x"])  # m/x: not in the table
def test_a_zero_cap_sends_no_request(tmp_path, fake, model):
    with pytest.raises(RuntimeError, match="cost cap"):
        embed_all(model, ["a", "b"], key="k", cache=tmp_path, dataset="d", cost_cap=0.0)
    assert fake.calls == 0


def test_the_cap_message_shows_a_sub_cent_cap(tmp_path, fake):
    with pytest.raises(RuntimeError, match=r"cost cap \$0\.000700 would be exceeded"):
        embed_all("m/x", ["x" * 6000] * 2, key="k", cache=tmp_path, dataset="d", cost_cap=0.0007)


GEMINI = "google/gemini-embedding-001"  # $0.15 per 1M input tokens in the price table
TEXTS = [f"{i}".ljust(1000, "x") for i in range(6)]  # 3 batches of 2000 chars ~ 1000 tokens
BATCH_USD = 1000 * 0.15 / 1e6


THAI = [f"{i}".ljust(1000, "\u0e01") for i in range(6)]  # 3 batches of 2000 Thai letters
BILLED = 2000 * 0.15 / 1e6  # a batch, if the tokenizer spends a token per Thai letter


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {"prompt_tokens": 2000},
        {"total_tokens": 2000},
        {"cost": None, "prompt_tokens": 2000},
        {"cost": 0, "prompt_tokens": 2000},
    ],
)  # $0 on a priced model
def test_the_cap_holds_when_a_response_has_no_cost(tmp_path, fake, usage):
    fake.usage = usage

    def run_(cap):
        return embed_all(GEMINI, THAI, key="k", cache=tmp_path, dataset="d", cost_cap=cap, batch=2)

    with pytest.raises(RuntimeError, match="cost cap"):
        run_(2.5 * BILLED)
    sent = fake.calls
    assert sent * BILLED <= 2.5 * BILLED  # what was billed never passes the cap
    mat, meta = run_(5.0)  # resumes, sends only the rest, never under-counts
    assert fake.calls == 3 and meta["fresh_cost"] >= (3 - sent) * BILLED - 1e-12
    assert mat.tolist() == [vec(t) for t in THAI]


def test_a_zero_cost_is_trusted_only_from_a_free_model(tmp_path, fake):
    fake.usage = {"cost": 0, "prompt_tokens": 1000}
    _, meta = embed_all(
        "nvidia/nemotron-3.5-embed-1b:free",
        TEXTS,
        key="k",
        cache=tmp_path,
        dataset="d",
        cost_cap=0.0,
        batch=2,
    )
    assert fake.calls == 3 and meta["fresh_cost"] == 0
    _, meta = embed_all(
        GEMINI, TEXTS, key="k", cache=tmp_path, dataset="d", cost_cap=5.0, batch=2
    )  # priced at $0.15/M: its $0 is not believed
    assert fake.calls == 6 and meta["fresh_cost"] == pytest.approx(3 * BATCH_USD)


def docs(tmp_path, texts, cost_cap=5.0):
    return bench_common.embed_docs(
        "m/x", texts, key="k", cache=tmp_path, dataset="d", cost_cap=cost_cap, batch=2
    )


def test_corpus_vectors_are_cached_per_document_text(tmp_path, fake):
    base = [f"doc {i}" for i in range(10)]
    variant = [t.upper() if i in (3, 7) else t for i, t in enumerate(base)]
    mat, fresh = docs(tmp_path, base)
    assert mat.tolist() == [vec(t) for t in base] and fresh > 0
    calls = fake.calls
    mat, _ = docs(tmp_path, variant)
    assert fake.calls == calls + 1  # the 2 changed texts: one batch of 2
    assert mat.tolist() == [vec(t) for t in variant]
    calls = fake.calls
    for texts in (base, variant, base[::-1], base + base):
        mat, fresh = docs(tmp_path, texts)
        assert mat.tolist() == [vec(t) for t in texts] and fresh == 0
    assert fake.calls == calls


def test_an_interrupted_corpus_pass_resumes_without_paying_twice(tmp_path, fake):
    texts = [f"doc {i}" for i in range(6)]  # 3 batches
    fake.fail_after = fake.calls + 2
    with pytest.raises(KeyboardInterrupt):
        docs(tmp_path, texts)
    fake.fail_after = None
    calls = fake.calls
    mat, fresh = docs(tmp_path, texts)
    assert fake.calls == calls + 1 and fresh == pytest.approx(0.01)
    assert mat.tolist() == [vec(t) for t in texts]


def test_token_estimate_counts_thai_denser_than_latin():
    assert bench_common.estimate_tokens("abcd" * 10) == 10
    assert bench_common.estimate_tokens("กขค") == pytest.approx(2.0)
    assert bench_common.estimate_tokens("ab กข") == pytest.approx(3 / 4 + 2 / 1.5)
    assert (
        bench_common.estimate_tokens("x" * 10 * bench_common.MAX_DOC_CHARS)
        == bench_common.MAX_DOC_CHARS / 4
    )  # what embed_all would send


def test_a_dataset_file_already_on_disk_never_contacts_the_hub(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")

    def contact(**kw):
        raise AssertionError(f"contacted the hub for {kw['filename']}")

    monkeypatch.setattr(hub, "hf_hub_download", contact)
    f = tmp_path / "org__repo" / "data" / "x.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text("{}")
    assert bench_common._hf_file("org/repo", "data/x.jsonl", str(tmp_path)) == str(f)
    with pytest.raises(AssertionError, match=r"hub for data/y\.jsonl"):
        bench_common._hf_file("org/repo", "data/y.jsonl", str(tmp_path))  # missing: download


def test_over_long_inputs_are_cut_and_resent_not_fatal(tmp_path, fake, monkeypatch):
    """OpenRouter answers HTTP 400 for an input past a short-context model's limit (it does
    not truncate), so embed_all cuts the batch's longest texts and resends, as the model's
    own tokenizer would truncate, instead of killing the run."""
    sent = []

    def limited(url, headers=None, json=None):
        sent.append(list(json["input"]))
        if any(len(t) > 900 for t in json["input"]):
            return Resp(
                400,
                {
                    "error": {
                        "message": "This model's maximum context length is 512 "
                        "tokens. However, your prompt contains at least 513"
                    }
                },
            )
        return Resp(
            200, {"data": [{"embedding": vec(t)} for t in json["input"]], "usage": {"cost": 0.0001}}
        )

    monkeypatch.setattr(fake, "post", staticmethod(limited))
    out, _ = embed_all(
        "baai/bge-base-en-v1.5",
        ["x" * 5000, "short"],
        key="k",
        cache=tmp_path,
        dataset="d",
        cost_cap=5.0,
        kind="c",
        batch=2,
    )
    assert out.shape[0] == 2
    assert all(len(t) <= 900 for t in sent[-1])
    assert sent[-1][1] == "short"  # short inputs are never cut


def test_paired_ci_is_a_seeded_bootstrap_of_the_paired_deltas():
    a = {f"q{i}": i % 3 / 2 for i in range(50)}
    assert bench_common.paired_ci(a, a) == (0.0, 0.0, 0.0)
    shifted = {q: v + 0.25 for q, v in a.items()}
    d, lo, hi = bench_common.paired_ci(shifted, a)
    assert d == lo == hi == pytest.approx(0.25)
    noisy = {q: v + (0.3 if int(q[1:]) % 2 else -0.1) for q, v in a.items()}
    d, lo, hi = bench_common.paired_ci(noisy, a)
    assert lo < d < hi and d == pytest.approx(0.1)
    assert bench_common.paired_ci(noisy, a) == (d, lo, hi)  # fixed seed
    with pytest.raises(AssertionError):  # never a silent score on the queries they share
        bench_common.paired_ci(noisy, {"q0": 0.0, "zz": 1.0})


def test_conv_ci_resamples_whole_conversations():
    b = {f"{c}_{t}": 0.0 for c in range(20) for t in range(1, 6)}
    a = {q: float(int(q.split("_")[0]) % 2) for q in b}  # a whole conversation wins or ties
    d, lo, hi = bench_common.conv_ci(a, b)
    turn = bench_common.paired_ci(a, b)
    assert d == turn[0] == 0.5
    assert hi - lo > 1.5 * (turn[2] - turn[1])  # turns of a conversation are not independent


def test_topiocqa_topics_cover_every_dev_turn(tmp_path):
    import json

    f = tmp_path / "McGill-NLP__TopiOCQA" / "data" / "topiocqa_valid.jsonl"
    f.parent.mkdir(parents=True)
    turns = [
        {"Conversation_no": 1, "Turn_no": 1, "Topic": "Dunkirk"},
        {"Conversation_no": 1, "Turn_no": 2, "Topic": "", "Gold_passage": {}},
        {"Conversation_no": 2, "Turn_no": 1, "Topic": "Nolan"},
        # UNANSWERABLE: no Topic, but its gold passage's title names the topic
        {
            "Conversation_no": 2,
            "Turn_no": 2,
            "Topic": "",
            "Gold_passage": {"title": "Nolan [SEP] Early life"},
        },
    ]
    f.write_text("\n".join(json.dumps(t) for t in turns))
    assert bench_common.load_topiocqa_topics(str(tmp_path)) == {
        "1_1": "Dunkirk",
        "1_2": "",
        "2_1": "Nolan",
        "2_2": "Nolan",
    }


def test_cloudflare_origin_errors_are_retried(tmp_path, fake):
    """A 520-524 is the provider's origin failing behind Cloudflare: transient (mE5 died on one)."""
    fake.script = [Resp(520), Resp(522), Resp(524)]
    mat, _ = run(tmp_path, ["a", "b"])
    assert mat.tolist() == [vec("a"), vec("b")] and len(fake.sleeps) == 3


def test_a_short_batch_is_resent_and_paid_for(tmp_path, fake, monkeypatch):
    """A provider can answer 200 with fewer vectors than inputs: ask again, count both."""
    sent = []

    def short_once(url, headers=None, json=None):
        sent.append(json["input"])
        texts = json["input"][: 1 if len(sent) == 1 else None]
        return Resp(200, {"data": [{"embedding": vec(t)} for t in texts], "usage": {"cost": 1e-9}})

    monkeypatch.setattr(fake, "post", staticmethod(short_once))
    monkeypatch.setattr(bench_common.time, "sleep", lambda s: None)
    out, meta = embed_all(
        "baai/bge-m3", ["a", "b"], key="k", cache=tmp_path, dataset="d", cost_cap=1.0, kind="c"
    )
    assert len(sent) == 2 and out.shape[0] == 2
    assert meta["cost"] > 1e-9  # the short reply may be billed too


def test_mqa_forum_keeps_the_answers_of_every_post(tmp_path):
    """Dropping other posts' answers would leave only right-ish documents to search."""
    import gzip
    import json

    post = "ถามเรื่องที่ {} หน่อยค่ะ"
    pages = [
        {
            "domain": "dek-d.com",
            "questions": [
                {"name": "", "text": post.format(i), "answers": [{"text": f"{i} " * 30}]}
            ],
        }
        for i in range(1100)
    ]
    f = tmp_path / "mqa-th" / "data.th.cqa.json.gz"
    f.parent.mkdir()
    with gzip.open(f, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(map(json.dumps, pages)))
    corpus, queries, qrels = bench_common.load_mqa_th("th-forum", str(tmp_path))
    assert (len(corpus), len(queries)) == (1100, 100)
    for q, text in queries.items():  # each post's own answer is the relevant one
        (d,) = qrels[q]
        assert text == post.format(corpus[d]["text"].split()[0])
