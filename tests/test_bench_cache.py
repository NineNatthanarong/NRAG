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
    """Stands in for httpx.Client. ``script`` holds canned responses consumed first;
    ``fail_after`` makes the n-th call raise KeyboardInterrupt (a Ctrl-C mid-run)."""

    calls = 0
    fail_after = None
    script: list = []

    def __init__(self, *a, **k):
        pass

    def post(self, url, headers=None, json=None):
        Fake.calls += 1
        if Fake.fail_after is not None and Fake.calls > Fake.fail_after:
            raise KeyboardInterrupt
        if Fake.script:
            return Fake.script.pop(0)
        return Resp(200, {"data": [{"embedding": vec(t)} for t in json["input"]],
                          "usage": {"cost": 0.01, "prompt_tokens": 5}})

    def close(self):
        pass


@pytest.fixture
def fake(monkeypatch):
    Fake.calls, Fake.fail_after, Fake.script = 0, None, []
    monkeypatch.setattr(httpx, "Client", Fake)
    sleeps = []
    monkeypatch.setattr(bench_common.time, "sleep", sleeps.append)
    Fake.sleeps = sleeps
    return Fake


def run(tmp_path, texts, kind="q", cost_cap=5.0):
    return embed_all("m/x", texts, key="k", cache=tmp_path, dataset="d", cost_cap=cost_cap,
                     kind=kind, batch=2)


def test_interrupted_reembed_never_serves_the_old_matrix(tmp_path, fake):
    a = [f"a{i}" for i in range(6)]
    b = [f"bb{i}" for i in range(6)]          # same count, new texts (a new cleaner version)
    run(tmp_path, a)
    fake.fail_after = fake.calls + 1          # the re-embed dies after its first batch
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, b)
    fake.fail_after = None
    mat, _ = run(tmp_path, b)
    assert mat.tolist() == [vec(t) for t in b]


def test_resume_ignores_shards_of_other_kinds(tmp_path, fake):
    fake.fail_after = fake.calls + 1          # an interrupted smoke run leaves a shard behind
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, ["s0", "s1", "s2", "s3"], kind="corpus_d2")
    texts = [f"t{i}" for i in range(6)]
    fake.fail_after = fake.calls + 1          # then the full run is interrupted too
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, texts, kind="corpus")
    fake.fail_after = None
    mat, _ = run(tmp_path, texts, kind="corpus")
    assert mat.tolist() == [vec(t) for t in texts]


def test_cost_cap_counts_only_this_runs_spend(tmp_path, fake):
    texts = [f"t{i}" for i in range(6)]       # 3 batches at $0.01
    fake.fail_after = fake.calls + 2
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, texts)
    fake.fail_after = None
    _, meta = run(tmp_path, texts, cost_cap=0.015)   # one batch left: $0.01 fits the cap
    assert meta["fresh_cost"] == pytest.approx(0.01)


def test_client_errors_fail_fast(tmp_path, fake):
    fake.script = [Resp(401, {"error": "bad key"})]
    with pytest.raises(RuntimeError, match="401"):
        run(tmp_path, ["a", "b"])
    assert fake.sleeps == []


def test_transient_errors_are_retried(tmp_path, fake):
    fake.script = [Resp(503), Resp(200, {"unexpected": True}),
                   Resp(429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})]
    mat, _ = run(tmp_path, ["a", "b"])
    assert mat.tolist() == [vec("a"), vec("b")] and len(fake.sleeps) == 3


def test_identical_strings_share_one_vector(tmp_path, fake):
    known: dict = {}
    raw, _ = embed_texts("m/x", ["x", "y", "x"], known, key="k", cache=tmp_path, dataset="d",
                         kind="q_raw", cost_cap=5.0)
    calls = fake.calls
    clean, fresh = embed_texts("m/x", ["x", "zz"], known, key="k", cache=tmp_path, dataset="d",
                               kind="q_clean_raw", cost_cap=5.0)
    assert (clean[0] == raw[0]).all() and clean[1].tolist() == vec("zz")
    assert fake.calls == calls + 1 and fresh == pytest.approx(0.01)
