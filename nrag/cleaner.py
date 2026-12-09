"""Public API: turn a raw chat message into a cleaner query for any embedder.

    from nrag import clean
    q = clean(user_message, history=chat_history)   # str -> str
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from . import rules

_HAS_WORD = re.compile(r"\w")


def _require_str(text: object, fn: str) -> None:
    if not isinstance(text, str):
        raise TypeError(f"{fn}() expects str, got {type(text).__name__}")


class Cleaner:
    """A reusable cleaner. Build one per glossary and call it per message."""

    def __init__(self, glossary: Mapping[str, str] | None = None) -> None:
        self._expand = rules.make_glossary(glossary or {})

    def __call__(self, text: str, history: Sequence[str] | None = None) -> str:
        _require_str(text, "clean")
        if history is not None and (isinstance(history, (str, bytes))
                                    or not isinstance(history, Sequence)):
            raise TypeError("history must be a list of previous user messages, oldest first")
        base = rules.normalize(text)
        if not base:
            return ""
        out = rules.strip_filler(rules.strip_markup(base))
        if not _HAS_WORD.search(out):  # all filler: keep the message rather than return nothing
            out = base
        current = self._expand(out)
        if history and rules.needs_history(out):
            previous = self(history[-1])  # cleaned on its own, without further history
            if previous:
                return f"{previous} {current}"
        return current


_DEFAULT = Cleaner()


def clean(text: str, *, history: Sequence[str] | None = None,
          glossary: Mapping[str, str] | None = None) -> str:
    """Clean one chat message into a search query. Deterministic, no I/O, stdlib only.

    ``history`` is the list of previous user messages, oldest first. ``glossary`` maps an
    abbreviation to its full form; for many calls with the same glossary, build a
    :class:`Cleaner` once instead.
    """
    cleaner = Cleaner(glossary) if glossary else _DEFAULT
    return cleaner(text, history=history)


def clean_document(text: str) -> str:
    """Normalize a document the same way queries are normalized (rule 1 only).

    Optional: only for users who re-embed their corpus. Queries never depend on it.
    """
    _require_str(text, "clean_document")
    return rules.normalize(text)
