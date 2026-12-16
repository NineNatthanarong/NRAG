"""Quickstart: clean a chat message before you embed it. Runs with no dependencies.

    python examples/quickstart.py
"""

from __future__ import annotations

from nrag import to_query, to_document


def embed(text: str) -> list[float]:
    """Stand-in for your embedder (OpenAI, bge-m3, sentence-transformers ...)."""
    return [float(len(text))]


history = ["Who directed Inception?"]                       # earlier user messages, oldest first
user_message = "thanks!! and who starred in it? 🙏🙏"

q = to_query(user_message, history=history)                    # the one line NRAG adds
vector = embed(q)                                           # your existing code, unchanged
print(f"{user_message!r} -> {q!r}")

print(repr(to_query("สวัสดีครับ ราคาเท่าไหร่ครับ")))                   # 'ราคาเท่าไหร่'
print(repr(to_document("Ｆｕｌｌ​width   text")))  # noqa: RUF001  documents: rule 1 only, per chunk
