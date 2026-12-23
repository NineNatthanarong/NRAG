"""Local LLM side of docs/conversation-holdout-plan.md: rewrites and final answers.

Start llama-server first (greedy, one slot):
    llama-server -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 16384 -np 1 --port 8089
    python benchmarks/mtrag_llm.py rewrite --data-dir datasets/mtrag --domains cloud --out rw/llm.jsonl
    python benchmarks/mtrag_llm.py answer --data-dir datasets/mtrag --domains cloud \
        --scores scores.json --convs 20 --out answers.jsonl

Both resume: finished lines are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from mtrag_bench import DOMAINS, SETS, load_corpus, load_turns, read_jsonl

URL = "http://127.0.0.1:8089/v1/chat/completions"
REWRITE = (
    "You turn the last user message of a chat into a standalone search query for a search "
    "engine.\n"
    "- Resolve references (it, they, he, that one, the first one, what about...) by writing "
    "out what they refer to, taken from earlier turns.\n"
    "- If the last message is already standalone or starts a new topic, do not add earlier "
    "topics.\n"
    "- Drop greetings, thanks, politeness, filler and emoji.\n"
    "- Keep the language of the last message. Do not answer it. Do not add facts that are not "
    "in the conversation.\n"
    "- Output only the query, on one line."
)
SHOTS = [
    ([("user", "who wrote the novel the hobbit"), ("agent", "J. R. R. Tolkien"),
      ("user", "when was he born?")], "when was J. R. R. Tolkien born?"),
    ([("user", "what is the capital of australia"), ("agent", "Canberra"),
      ("user", "hi! how many moons does jupiter have? thanks")],
     "how many moons does jupiter have?"),
    ([("user", "ค่าส่งไปเชียงใหม่เท่าไหร่ครับ"), ("agent", "50 บาทค่ะ"),
      ("user", "แล้วถ้าส่งด่วนล่ะครับ")], "ค่าส่งด่วนไปเชียงใหม่เท่าไหร่"),
]
ANSWER = (
    "You are a helpful assistant. Answer the user's last message in a short paragraph, using "
    "only the passages given. If they do not contain the answer, say so briefly."
)
CLOSED = "You are a helpful assistant. Answer the user's last message in a short paragraph."


def render(dialog: list[tuple[str, str]], with_answers: bool) -> str:
    body = "\n".join(f"{'User' if who == 'user' else 'Assistant'}: {text}"
                     for who, text in dialog if text and (with_answers or who == "user"))
    return f"Conversation:\n{body}\n\nStandalone query:"


def rewrite_messages(dialog: list[tuple[str, str]], with_answers: bool) -> list[dict]:
    out = [{"role": "system", "content": REWRITE}]
    for shot, query in SHOTS:
        out += [{"role": "user", "content": render(shot, with_answers)},
                {"role": "assistant", "content": query}]
    return [*out, {"role": "user", "content": render(dialog, with_answers)}]


def answer_messages(dialog: list[tuple[str, str]], passages: list[str]) -> list[dict]:
    out = [{"role": "system", "content": ANSWER if passages else CLOSED}]
    out += [{"role": "user" if who == "user" else "assistant", "content": text}
            for who, text in dialog]
    if passages:
        block = "\n\n".join(f"[{i}] {p.strip()}" for i, p in enumerate(passages, 1))
        out[-1] = {"role": "user", "content": f"Passages:\n{block}\n\nMessage: {dialog[-1][1]}"}
    return out


def chat(messages: list[dict], max_tokens: int) -> tuple[str, float]:
    body = {"messages": messages, "temperature": 0, "seed": 0, "max_tokens": max_tokens,
            "cache_prompt": True}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    return text.strip(), time.perf_counter() - t0


def first_line(s: str) -> str:
    return (s.split("\n")[0].strip().strip('"').removeprefix("Standalone query:")).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=("rewrite", "answer"))
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--domains", nargs="+", choices=DOMAINS, required=True)
    ap.add_argument("--with-answers", action="store_true", help="rewrite: show assistant turns")
    ap.add_argument("--scores", type=Path, help="answer: output of mtrag_bench.py")
    ap.add_argument("--arms", nargs="+", default=["closed", "oracle", "none", "nrag", "llm"])
    ap.add_argument("--convs", type=int, help="answer: conversations per set and domain")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], r.get("arm")) for r in read_jsonl(args.out)} if args.out.exists() else set()
    scores = json.loads(args.scores.read_text(encoding="utf-8")) if args.scores else {}
    with open(args.out, "a", encoding="utf-8") as fh:
        def save(**row):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()

        for domain in args.domains:
            corpus = load_corpus(args.data_dir, domain) if args.task == "answer" else {}
            for name in SETS:
                turns = load_turns(args.data_dir, name, domain)
                if args.task == "rewrite":
                    for q, t in turns.items():
                        if (q, None) in done:
                            continue
                        text, sec = chat(rewrite_messages(t["dialog"], args.with_answers), 64)
                        save(id=q, text=first_line(text) or t["q"], sec=round(sec, 2))
                    continue
                convs = sorted({t["conv"] for t in turns.values() if t["hist"]},
                               key=lambda c: hashlib.sha256(c.encode()).hexdigest())
                keep = set(convs[: args.convs])
                for q, t in turns.items():
                    if not t["hist"] or t["conv"] not in keep:
                        continue
                    same: dict[tuple, str] = {}
                    for arm in args.arms:
                        if arm == "closed":
                            passages = []
                        elif arm == "oracle":
                            passages = t["oracle"][:5]
                        else:
                            top = scores[f"{name}|{domain}|bm25|{arm}"]["top5"][q]
                            passages = [corpus[d]["text"] for d in top]
                        if (q, arm) in done:
                            continue
                        key = tuple(passages)
                        sec = 0.0
                        if key not in same:
                            same[key], sec = chat(answer_messages(t["dialog"], passages), 200)
                        save(id=q, arm=arm, set=name, domain=domain, text=same[key],
                             sec=round(sec, 2))


if __name__ == "__main__":
    main()
