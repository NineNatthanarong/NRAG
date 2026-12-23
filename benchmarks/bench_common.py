"""Shared helpers for the query-cleaning benchmarks.

Dataset loaders (BEIR, MIRACL-th, TopiOCQA), the OpenRouter embedding client with its disk
cache, and cosine retrieval scored with ``ir_metrics``. Nothing here imports ``nrag``:
the benchmark must keep working after the v0.1 code is deleted.

Bench-only dependencies: numpy, httpx, huggingface_hub (``pip install "nrag[bench]"``).
"""

from __future__ import annotations

import gzip
import io
import json
import os
import random
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from ir_metrics import evaluate_run

MODELS = [
    ("openai/text-embedding-3-small", "te3-small"),
    ("qwen/qwen3-embedding-4b", "qwen3-4b"),
]
METRICS = ("ndcg@10", "recall@10", "recall@100", "mrr")

API_URL = "https://openrouter.ai/api/v1/embeddings"
MAX_DOC_CHARS = 6000          # truncation guard (≈1500 tokens; both models have ≥8k ctx)
# 512-token models start shorter, so the cut-and-resend on HTTP 400 rarely has to run
MAX_CHARS = {m: 2000 for m in ("sentence-transformers/all-minilm-l6-v2",
                               "sentence-transformers/all-mpnet-base-v2", "intfloat/e5-base-v2",
                               "intfloat/multilingual-e5-large", "baai/bge-base-en-v1.5")}
BATCH = 128
MAX_RETRIES = 10
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}  # else fail fast
COST_CAP_USD = 5.0
# USD per 1M input tokens, OpenRouter list prices on 2026-12-10. The cap counts usage.cost;
# these price a batch before it is sent, and a response that leaves cost out.
PRICES_PER_M = {
    "nvidia/nemotron-3.5-embed-1b:free": 0.0,
    "nvidia/nemotron-3.5-embed-8b:free": 0.0,
    "sentence-transformers/all-minilm-l6-v2": 0.005,
    "sentence-transformers/all-mpnet-base-v2": 0.005,
    "intfloat/e5-base-v2": 0.005,
    "baai/bge-base-en-v1.5": 0.005,
    "intfloat/multilingual-e5-large": 0.010,
    "baai/bge-m3": 0.010,
    "qwen/qwen3-embedding-8b": 0.010,
    "qwen/qwen3-embedding-4b": 0.020,
    "openai/text-embedding-3-small": 0.020,
    "mongodb/voyage-4-lite": 0.020,
    "cohere/embed-multilingual-v3.0": 0.100,
    "mistralai/mistral-embed-2312": 0.100,
    "openai/text-embedding-3-large": 0.130,
    "google/gemini-embedding-001": 0.150,
}
# (query prefix, document prefix) the model card asks for. The prefix is part of the text
# sent, so it is in every cache key, and it is applied alike to every arm.
_QWEN_Q = ("Instruct: Given a web search query, retrieve relevant passages that answer the "
           "query\nQuery: ")
PREFIXES = {
    "intfloat/e5-base-v2": ("query: ", "passage: "),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
    "baai/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "qwen/qwen3-embedding-4b": (_QWEN_Q, ""),
    "qwen/qwen3-embedding-8b": (_QWEN_Q, ""),
}
# Languages a model was trained for; a model not listed handles both.
LANGS = {m: ("en",) for m in ("sentence-transformers/all-minilm-l6-v2",
                              "sentence-transformers/all-mpnet-base-v2",
                              "intfloat/e5-base-v2", "baai/bge-base-en-v1.5")}
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"

Corpus = Dict[str, dict]           # doc_id -> {"title": str, "text": str}
Queries = Dict[str, str]           # query_id -> text
Qrels = Dict[str, Dict[str, int]]  # query_id -> {doc_id: relevance}


def slug(model_id: str) -> str:
    return model_id.replace("/", "_")


def cache_dir(base: Path, model_id: str, dataset: str) -> Path:
    return base / slug(model_id) / dataset


def price_per_token(model: str) -> float:
    # shortcut: a model missing from the table is priced as the dearest one; add it to the table
    return PRICES_PER_M.get(model, max(PRICES_PER_M.values())) / 1e6


_THAI_CHAR = re.compile("[\u0e00-\u0e7f]")


def estimate_tokens(text: str) -> float:
    """Tokens a text will cost, before sending it: Latin chars/4, Thai chars/1.5."""
    text = text[:MAX_DOC_CHARS]  # what embed_all sends
    thai = len(_THAI_CHAR.findall(text))
    return (len(text) - thai) / 4 + thai / 1.5


def supports(model: str, lang: str) -> bool:
    return lang in LANGS.get(model, ("en", "th"))


def _sha(texts: list[str]) -> str:
    import hashlib

    return hashlib.sha256("\x1f".join(texts).encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------ OpenRouter client
def _shards(cdir: Path, kind: str) -> list[tuple[int, Path]]:
    """This kind's own shard files (shard_<kind>_<N>.npy), never another kind's: the
    smoke kind corpus_d200 must not leak into kind corpus."""
    pat = re.compile(rf"shard_{re.escape(kind)}_(\d+)\.npy")
    return sorted((int(m.group(1)), p) for p in cdir.glob("shard_*.npy")
                  if (m := pat.fullmatch(p.name)))


def _retry_after(value: str | None) -> float:
    """Seconds from a Retry-After header (delta-seconds or HTTP date), clamped to 0..60."""
    if not value:
        return 0.0
    try:
        secs = float(value)
    except ValueError:
        from email.utils import parsedate_to_datetime
        try:
            secs = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError):
            return 0.0
    return min(60.0, max(0.0, secs))


def embed_all(model: str, texts: list[str], *, key: str, cache: Path,
              dataset: str, cost_cap: float, kind: str = "corpus",
              batch: int = BATCH) -> tuple[np.ndarray, dict]:
    """Embed ``texts`` (batched, retried, disk-cached). Returns (matrix, meta).

    ``meta["fresh_cost"]`` is what this call spent (0.0 on a cache hit). A batch is never
    sent if its bound (UTF-8 bytes + 2 per input: no byte-level BPE, WordPiece or
    SentencePiece tokenizer emits more tokens, at ``PRICES_PER_M``) would take this call
    past ``cost_cap``. A response without ``usage.cost``, or with $0 for a model the table
    prices, is counted from its tokens, else from that bound. Those two fallbacks are only
    as right as ``PRICES_PER_M``: a stale price there under-counts, and no code can tell.

    Cache is written per batch (``shard_{kind}_NNN.npy`` + ``meta_{kind}.json``), so a
    crash or a cost-cap abort resumes from where it stopped instead of re-paying for
    work. ``kind`` separates the corpus and each query arm in the same model/dataset dir.
    A cached matrix is reused only when the exact texts match (``texts_sha``), so editing
    the noiser or the cleaner can never serve stale vectors.
    """
    import httpx

    cdir = cache_dir(cache, model, dataset)
    npy = cdir / f"matrix_{kind}.npy"
    meta = cdir / f"meta_{kind}.json"
    sha = _sha(texts)
    if npy.exists() and meta.exists():
        m = json.loads(meta.read_text())
        if m.get("n") == len(texts) and m.get("texts_sha") == sha:
            print(f"  [cache] {model} / {dataset} [{kind}]: {len(texts)} vectors, "
                  f"${m['cost']:.4f} spent previously", file=sys.stderr)
            return np.load(npy), {**m, "fresh_cost": 0.0}

    # A final matrix that is not for these texts must never be served later: if this run
    # is interrupted after its first batch rewrites the meta, the old matrix would match it.
    npy.unlink(missing_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)
    key = key.strip()  # h11 rejects a header value with stray whitespace/CR and quotes it back
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    n_batches = (len(texts) + batch - 1) // batch
    cost = 0.0
    tokens = 0
    dim = None
    n_done = 0

    # resume: load any completed shards and their recorded cost
    shards: dict[int, np.ndarray] = {}
    if meta.exists():
        m = json.loads(meta.read_text())
        if m.get("n") == len(texts) and m.get("texts_sha") == sha:
            cost, tokens = m["cost"], m["tokens"]
            for idx, p in _shards(cdir, kind):
                arr = np.load(p)
                shards[idx] = arr
                n_done += len(arr)
            dim = m["dim"]
            print(f"  [resume] {model} / {dataset} [{kind}]: {n_done}/{len(texts)} vectors cached, "
                  f"${cost:.4f} already spent", file=sys.stderr)
        else:  # stale shards from different texts must not be mixed in
            for _, p in _shards(cdir, kind):
                p.unlink()

    prior_cost = cost  # spent by earlier, interrupted runs of this same matrix
    price = price_per_token(model)
    client = httpx.Client(timeout=120.0)
    last: object = None
    try:
        for i in range(0, len(texts), batch):
            idx = i // batch
            if idx in shards:
                continue
            chunk = []
            for t in texts[i:i + batch]:
                txt = t[:MAX_CHARS.get(model, MAX_DOC_CHARS)].strip()
                if not txt:  # empty inputs -> 400 "too_small" on OpenRouter; use a neutral vector
                    txt = " "
                chunk.append(txt)
            est = sum(len(t.encode("utf-8")) + 2 for t in chunk) * price  # never under
            if cost - prior_cost + est > cost_cap:
                raise RuntimeError(f"cost cap ${cost_cap:.6f} would be exceeded (spent "
                                   f"${cost - prior_cost:.6f} this run, next batch "
                                   f"~${est:.6f}); aborting. Rerun to resume from cache.")
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    r = client.post(API_URL, headers=headers,
                                    json={"model": model, "input": chunk})
                except (httpx.LocalProtocolError, UnicodeEncodeError):  # a malformed request
                    # (bad header, non-ASCII key): no retry helps; ``from None`` drops the value
                    raise RuntimeError(f"embedding request for {model} could not be built: check "
                                       "OPENROUTER_API_KEY for stray characters") from None
                except httpx.HTTPError as e:
                    r = None
                    last = type(e).__name__  # never str(e): transport errors can quote headers
                body = ""
                if r is not None:
                    try:  # redact before cutting, so no prefix of the key survives
                        body = (r.text.replace(key, "***") if key else r.text)[:200]
                        body = body.replace("\n", " ")
                    except Exception:
                        body = ""
                if r is not None and r.status_code == 200:
                    try:
                        d = r.json()
                        rows = [x["embedding"] for x in d["data"]]
                    except (ValueError, KeyError, TypeError) as e:  # a 200 without vectors
                        last = f"malformed 200 ({type(e).__name__})"
                    else:
                        if dim is None and rows:
                            dim = len(rows[0])
                        if any(len(x) != dim for x in rows):
                            raise RuntimeError(f"bad embedding batch from {model}: mixed sizes")
                        if len(rows) != len(chunk):  # a provider dropped some: may be billed
                            cost += est
                            last, body = f"{len(rows)} rows for {len(chunk)} inputs", ""
                            if cost - prior_cost + est > cost_cap:
                                raise RuntimeError(f"cost cap ${cost_cap:.6f} would be exceeded "
                                                   f"by resending a short batch from {model}")
                            time.sleep(1.5 ** attempt)
                            continue
                        shards[idx] = np.asarray(rows, dtype=np.float32)
                        np.save(cdir / f"shard_{kind}_{idx:03d}.npy", shards[idx])
                        u = d.get("usage") or {}
                        n_tok = u.get("prompt_tokens") or u.get("total_tokens")
                        paid = u.get("cost")
                        if paid is not None and (float(paid) > 0 or price == 0):
                            cost += float(paid)  # $0 is believed only from a free model
                        else:  # no cost reported: price the tokens, else the bound
                            cost += n_tok * price if n_tok else est
                        tokens += int(n_tok or 0)
                        n_done += len(rows)
                        m = {"model": model, "dataset": dataset, "kind": kind, "n": len(texts),
                             "dim": dim, "cost": cost, "tokens": tokens,
                             "texts_sha": sha, "done": n_done,
                             "date": time.strftime("%Y-%m-%d")}
                        meta.write_text(json.dumps(m, indent=2))
                        break
                elif (r is not None and r.status_code == 400 and "context length" in body
                      and max(map(len, chunk)) > 64):
                    # OpenRouter rejects an input past a short-context model's limit instead of
                    # truncating it: cut the longest texts by a quarter and resend, as the model's
                    # own tokenizer would truncate (every arm gets the same cut for that text)
                    cut = int(max(map(len, chunk)) * 0.75)
                    chunk = [t[:cut] for t in chunk]
                    continue
                elif r is not None and r.status_code not in RETRY_STATUS:
                    raise RuntimeError(f"embedding request rejected for {model}: "
                                       f"HTTP {r.status_code}: {body}")
                elif r is not None:
                    last = r.status_code
                wait = min(60.0, 1.5 ** attempt * (0.5 + 0.5 * random.random()))
                if r is not None and r.status_code == 429:
                    wait = max(wait, _retry_after(r.headers.get("retry-after")))
                print(f"  [retry {attempt}/{MAX_RETRIES}] {model} {last}: {body} — wait {wait:.1f}s",
                      file=sys.stderr)
                time.sleep(wait)
            else:
                raise RuntimeError(f"embedding failed for {model} after {MAX_RETRIES} tries: {last}")
            if n_done % (batch * 25) == 0:
                print(f"  {model} / {dataset}: {n_done}/{len(texts)} "
                      f"(~${cost:.3f})", file=sys.stderr)
            if cost - prior_cost > cost_cap:  # the cap is this run's budget, not the matrix's
                raise RuntimeError(f"cost cap ${cost_cap:.6f} exceeded (spent "
                                   f"${cost - prior_cost:.6f} this run); aborting. "
                                   f"Rerun to resume from cache.")
    finally:
        client.close()

    mat = np.concatenate([shards[i] for i in range(n_batches)], axis=0)
    if mat.shape[0] != len(texts):
        raise RuntimeError(f"{kind}: assembled {mat.shape[0]} vectors for {len(texts)} texts")
    m = {"model": model, "dataset": dataset, "kind": kind, "n": len(texts), "dim": dim,
         "cost": cost, "tokens": tokens, "texts_sha": sha, "done": len(texts),
         "date": time.strftime("%Y-%m-%d")}
    np.save(npy, mat)
    for _, p in _shards(cdir, kind):
        p.unlink()
    meta.write_text(json.dumps(m, indent=2))
    return mat, {**m, "fresh_cost": cost - prior_cost}


def doc_store(cache: Path, model: str, dataset: str) -> dict[str, np.ndarray]:
    """Cached corpus vectors of ``embed_docs``: sha of the exact text -> vector (memory-mapped)."""
    cdir = cache_dir(cache, model, dataset)
    store: dict[str, np.ndarray] = {}
    for keys in sorted(cdir.glob("keys_docs_*.json")):
        npy = cdir / f"matrix_{keys.stem[len('keys_'):]}.npy"
        if npy.exists():
            store.update(zip(json.loads(keys.read_text()), np.load(npy, mmap_mode="r"),
                             strict=True))
    return store


def embed_docs(model: str, texts: list[str], *, key: str, cache: Path, dataset: str,
               cost_cap: float, batch: int = BATCH) -> tuple[np.ndarray, float]:
    """Corpus vectors cached per document: the sha of the exact text -> its vector.

    Each pass over not-yet-seen texts is one append-only pair: ``embed_all``'s resumable
    ``matrix_docs_<sha>.npy`` plus ``keys_docs_<sha>.json`` (one key per row). A document
    variant that changes a few texts thus embeds only those. Returns (matrix, fresh cost).
    """
    cdir = cache_dir(cache, model, dataset)
    store = doc_store(cache, model, dataset)
    shas = [_sha([t]) for t in texts]
    missing = sorted({t for t, s in zip(texts, shas, strict=True) if s not in store})
    fresh = 0.0
    if missing:
        kind = f"docs_{_sha(missing)}"  # the same missing set resumes the same shards
        mat, meta = embed_all(model, missing, key=key, cache=cache, dataset=dataset,
                              cost_cap=cost_cap, kind=kind, batch=batch)
        new = [_sha([t]) for t in missing]
        (cdir / f"keys_{kind}.json").write_text(json.dumps(new))
        store.update(zip(new, mat, strict=True))
        fresh = meta["fresh_cost"]
    return np.stack([store[s] for s in shas]), fresh


def embed_texts(model: str, texts: list[str], known: dict, *, key: str, cache: Path,
                dataset: str, kind: str, cost_cap: float) -> tuple[np.ndarray, float]:
    """Vectors for ``texts``, reusing ``known`` (text -> vector) for strings seen before.

    An arm that leaves a query unchanged thus scores it with the very same vector as the raw
    arm: no call-to-call API jitter inside the 0.002 harm gate, and no paying twice. Only new
    unique strings are embedded (cached under ``kind``). Returns (matrix, fresh cost).
    """
    new = sorted({t for t in texts if t not in known})
    fresh = 0.0
    if new:
        mat, meta = embed_all(model, new, key=key, cache=cache, dataset=dataset, kind=kind,
                              cost_cap=cost_cap)
        known.update(zip(new, mat, strict=True))
        fresh = meta["fresh_cost"]
    return np.stack([known[t] for t in texts]), fresh


def dense_search(emb_corpus: np.ndarray, emb_queries: np.ndarray, doc_ids: list[str],
                 query_ids: list[str], *, k: int = 100) -> dict[str, dict[str, float]]:
    """Cosine top-k: {query_id: {doc_id: score}}."""
    q = emb_queries / np.maximum(np.linalg.norm(emb_queries, axis=1, keepdims=True), 1e-12)
    d = emb_corpus / np.maximum(np.linalg.norm(emb_corpus, axis=1, keepdims=True), 1e-12)
    run: dict[str, dict[str, float]] = {}
    for start in range(0, len(query_ids), 256):  # bounded memory on large corpora
        sims = q[start:start + 256] @ d.T
        for row, qid in enumerate(query_ids[start:start + 256]):
            top = np.argpartition(-sims[row], min(k, len(doc_ids) - 1))[:k]
            top = top[np.argsort(-sims[row][top])]
            run[qid] = {doc_ids[j]: float(sims[row, j]) for j in top}
    return run


def dense_run(emb_corpus: np.ndarray, emb_queries: np.ndarray,
              doc_ids: list[str], query_ids: list[str], qrels, *, k: int = 100) -> dict:
    """Cosine top-k retrieval scored with ``METRICS``."""
    return evaluate_run(qrels, dense_search(emb_corpus, emb_queries, doc_ids, query_ids, k=k),
                        METRICS)


def paired_ci(a: dict[str, float], b: dict[str, float], *, n_boot: int = 1000,
              seed: int = 0) -> tuple[float, float, float]:
    """Mean of a - b and its paired-bootstrap 95% CI (``n_boot`` resamples of the queries,
    fixed ``seed``). Both sides must score the same queries."""
    assert a.keys() == b.keys(), "the two sides cover different queries"
    qs = sorted(a)
    d = np.array([a[q] - b[q] for q in qs])
    means = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def conv_ci(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, float]:
    """Turn-weighted mean of a - b and its 95% CI from resampling whole conversations
    (turn ids "{conversation}_{turn}"), 1000 resamples, seed 0."""
    assert a.keys() == b.keys(), "the two sides cover different queries"
    qs = sorted(a)
    convs = sorted({q.rsplit("_", 1)[0] for q in qs})
    at = {c: i for i, c in enumerate(convs)}
    s, n = np.zeros(len(convs)), np.zeros(len(convs))
    for q in qs:
        s[at[q.rsplit("_", 1)[0]]] += a[q] - b[q]
        n[at[q.rsplit("_", 1)[0]]] += 1
    idx = np.random.default_rng(0).integers(0, len(convs), (1000, len(convs)))
    lo, hi = np.percentile(s[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
    return float(s.sum() / n.sum()), float(lo), float(hi)


# ------------------------------------------------------------------ datasets
def load_beir_stdlib(dataset: str, data_dir: str = "datasets",
                     split: str = "test") -> Tuple[Corpus, Queries, Qrels]:
    """Download + parse a BEIR dataset with the standard library only."""
    root = os.path.join(data_dir, dataset)
    if not os.path.exists(os.path.join(root, "corpus.jsonl")):
        os.makedirs(data_dir, exist_ok=True)
        url = BEIR_URL.format(name=dataset)
        print(f"downloading {url} ...", file=sys.stderr)
        with urllib.request.urlopen(url) as resp:
            data = resp.read()
        zipfile.ZipFile(io.BytesIO(data)).extractall(data_dir)

    corpus: Corpus = {}
    with open(os.path.join(root, "corpus.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            corpus[str(d["_id"])] = {"title": d.get("title", ""), "text": d.get("text", "")}

    queries: Queries = {}
    with open(os.path.join(root, "queries.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            queries[str(d["_id"])] = d["text"]

    qrels: Qrels = {}
    with open(os.path.join(root, "qrels", f"{split}.tsv"), encoding="utf-8") as fh:
        next(fh)  # header
        for line in fh:
            qid, did, score = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[did] = int(score)
    queries = {qid: q for qid, q in queries.items() if qid in qrels}
    return corpus, queries, qrels


def _hf_file(repo: str, filename: str, data_dir: str) -> str:
    """The local copy if there is one (no network: the hub would be asked for its etag every
    run), else a download into it."""
    local_dir = os.path.join(data_dir, repo.replace("/", "__"))
    path = os.path.join(local_dir, filename)
    if os.path.isfile(path):
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename,
                           local_dir=local_dir)


def load_miracl_th(data_dir: str = "datasets", n_distractors: int = 50_000,
                   seed: int = 0) -> Tuple[Corpus, Queries, Qrels]:
    """MIRACL Thai dev: topics + qrels, corpus = every judged passage + sampled distractors.

    shortcut: the full Thai corpus is ~540k passages; embedding it twice blows the cost cap.
    Judged passages (relevant and judged-non-relevant) plus ``n_distractors`` sampled ones
    inflate absolute scores but keep arm-vs-arm deltas comparable. Upgrade: full corpus.
    """
    topics = _hf_file("miracl/miracl", "miracl-v1.0-th/topics/topics.miracl-v1.0-th-dev.tsv", data_dir)
    qrel_f = _hf_file("miracl/miracl", "miracl-v1.0-th/qrels/qrels.miracl-v1.0-th-dev.tsv", data_dir)

    queries: Queries = {}
    with open(topics, encoding="utf-8") as fh:
        for line in fh:
            qid, text = line.rstrip("\n").split("\t", 1)
            queries[qid] = text

    qrels: Qrels = {}
    judged: set[str] = set()
    with open(qrel_f, encoding="utf-8") as fh:
        for line in fh:
            qid, _, did, rel = line.split()
            judged.add(did)
            if int(rel) > 0:
                qrels.setdefault(qid, {})[did] = int(rel)
    queries = {q: t for q, t in queries.items() if q in qrels}

    rng = random.Random(seed)
    corpus: Corpus = {}
    reservoir: List[Tuple[str, dict]] = []
    seen = 0
    for part in ("docs-0.jsonl.gz", "docs-1.jsonl.gz"):
        path = _hf_file("miracl/miracl-corpus", f"miracl-corpus-v1.0-th/{part}", data_dir)
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                did = str(d["docid"])
                doc = {"title": d.get("title", ""), "text": d.get("text", "")}
                if did in judged:
                    corpus[did] = doc
                    continue
                seen += 1  # reservoir sampling keeps memory at n_distractors docs
                if len(reservoir) < n_distractors:
                    reservoir.append((did, doc))
                else:
                    j = rng.randrange(seen)
                    if j < n_distractors:
                        reservoir[j] = (did, doc)
    corpus.update(reservoir)
    return corpus, queries, qrels


def load_mqa_th(name: str, data_dir: str = "datasets", n_docs: int = 20_000,
                seed: int = 7) -> Tuple[Corpus, Queries, Qrels]:
    """Real Thai posts and their answers (MQA, clips/mqa on Hugging Face, data.th.cqa.json.gz
    in DATA_DIR/mqa-th): "th-forum" is dek-d.com, "th-health" is the ask-a-doctor questions of
    hd.co.th and honestdocs.co. A post is title + text, first 600 characters; its relevant
    documents are its own answers of 40+ characters. 1,500 posts, never used for tuning
    (the first 1,000 of the shuffle were).

    th-forum searches every answer on the board.

    shortcut: th-health is cut to the 1,500 posts' answers plus random ones up to ``n_docs``
    (150k answers would cost $0.7 per embedder); scores are inflated, gaps comparable.
    """
    domains = {"th-forum": {"dek-d.com"}, "th-health": {"honestdocs.co", "hd.co.th"}}[name]

    def plain(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()

    docs: List[str] = []
    posts: List[Tuple[str, List[int]]] = []
    seen: set[str] = set()
    with gzip.open(os.path.join(data_dir, "mqa-th", "data.th.cqa.json.gz"), "rt",
                   encoding="utf-8") as fh:
        for page in map(json.loads, fh):
            if page.get("domain") not in domains:
                continue
            for q in page["questions"]:
                title, body = q.get("name") or "", q.get("text") or ""
                same = title.strip()[:30] == body.strip()[:30]
                post = plain(re.sub("=+", " ", body if same else f"{title} {body}"))
                answers = [a for a in (plain(x["text"] or "") for x in q["answers"])
                           if len(a) >= 40]
                if post in seen or len(post) < 10 or not answers or not re.search("[ก-ฮ]", post):
                    continue
                seen.add(post)
                posts.append((post[:600], list(range(len(docs), len(docs) + len(answers)))))
                docs += answers
    rng = random.Random(seed)
    rng.shuffle(posts)
    held = posts[1000:2500]
    keep = set(range(len(docs)))
    if name == "th-health":
        keep = {d for _, rel in held for d in rel}
        rest = [d for d in range(len(docs)) if d not in keep]
        keep.update(rng.sample(rest, n_docs - len(keep)))
    corpus = {f"{d:06d}": {"title": "", "text": docs[d]} for d in sorted(keep)}
    queries = {f"{i:04d}": post for i, (post, _) in enumerate(held)}
    qrels = {f"{i:04d}": {f"{d:06d}": 1 for d in rel} for i, (_, rel) in enumerate(held)}
    return corpus, queries, qrels


def load_topiocqa(data_dir: str = "datasets", n_corpus: int = 20_000,
                  seed: int = 0) -> Tuple[Corpus, Dict[str, Tuple[str, List[str]]], Qrels]:
    """TopiOCQA dev turns with their user history; corpus = gold passages (+ train padding).

    shortcut: the real corpus is ~25M Wikipedia passages. Gold passages of dev turns padded
    with train gold passages up to ``n_corpus`` keep with-vs-without-history comparable at a
    tiny cost. Absolute scores are inflated. Upgrade: the full wiki corpus.
    """
    def read(split: str) -> List[dict]:
        path = _hf_file("McGill-NLP/TopiOCQA", f"data/topiocqa_{split}.jsonl", data_dir)
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh]

    corpus: Corpus = {}
    turns: Dict[str, Tuple[str, List[str]]] = {}
    qrels: Qrels = {}
    for t in read("valid"):
        gold = t.get("Gold_passage") or {}
        did = str(gold.get("id") or "")
        if not did:
            continue
        qid = f"{t['Conversation_no']}_{t['Turn_no']}"
        history = [str(x) for x in t.get("Context", [])[0::2]]  # Context alternates Q, A
        turns[qid] = (t["Question"], history)
        qrels[qid] = {did: 1}
        corpus[did] = {"title": gold.get("title", ""), "text": gold.get("text", "")}

    pad = []
    for t in read("train"):
        gold = t.get("Gold_passage") or {}
        did = str(gold.get("id") or "")
        if did and did not in corpus:
            pad.append((did, {"title": gold.get("title", ""), "text": gold.get("text", "")}))
    pad = list(dict(pad).items())
    random.Random(seed).shuffle(pad)
    for did, doc in pad[: max(0, n_corpus - len(corpus))]:
        corpus[did] = doc
    return corpus, turns, qrels


def load_topiocqa_topics(data_dir: str = "datasets") -> Dict[str, str]:
    """The topic of every TopiOCQA dev turn, keyed like ``load_topiocqa``'s turns
    ("{Conversation_no}_{Turn_no}"), so a turn's previous turn is always there. ``Topic``
    is empty on the 174 UNANSWERABLE turns; their gold passage's title ("<topic> [SEP]
    <section>") still names it, and equals ``Topic`` on every answerable dev turn."""
    path = _hf_file("McGill-NLP/TopiOCQA", "data/topiocqa_valid.jsonl", data_dir)
    with open(path, encoding="utf-8") as fh:
        return {f"{t['Conversation_no']}_{t['Turn_no']}": str(
                    t.get("Topic") or (t.get("Gold_passage") or {}).get("title", "")
                    .split(" [SEP] ")[0])
                for t in map(json.loads, fh)}
