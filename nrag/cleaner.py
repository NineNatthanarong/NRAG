"""Public API: turn a raw chat message into a search query for any embedder.

from nrag import to_query
q = to_query(user_message, history=chat_history)   # str -> str
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from . import rules

_HAS_WORD = re.compile("[^\\Wๆ]")  # ๆ only repeats a word: alone ("ครับ ๆ" -> "ๆ") it is none
_CARRY_CHARS = 200


def _require_str(text: object, fn: str) -> None:
    if not isinstance(text, str):
        raise TypeError(f"{fn}() expects str, got {type(text).__name__}")


class Cleaner:
    """A reusable cleaner. Build one per glossary and call it per message."""

    def __init__(self, glossary: Mapping[str, str] | None = None) -> None:
        if glossary is not None and not isinstance(glossary, Mapping):
            raise TypeError(
                "glossary must be a mapping of abbreviation to full form, "
                f"got {type(glossary).__name__}"
            )
        self._expand, self._terms = rules.make_glossary(glossary or {})

    def __call__(self, text: str, history: Sequence[str] | None = None) -> str:
        _require_str(text, "to_query")
        if history is not None and (
            isinstance(history, (str, bytes)) or not isinstance(history, Sequence)
        ):
            raise TypeError("history must be a list of previous user messages, oldest first")
        # rule 5 looks back at most 3 turns. Indexed, not sliced: a deque is a Sequence but
        # cannot slice, and list(history) would copy a long history on every call.
        n = len(history) if history else 0
        recent = [history[i] for i in range(max(n - 3, 0), n)]
        for turn in recent:
            if not isinstance(turn, str):
                raise TypeError(f"history items must be str, got {type(turn).__name__}")
        base = rules.normalize(text)
        if not base:
            return ""
        marked = rules.strip_markup(base)
        out = rules.strip_filler(marked, self._terms)
        if not _HAS_WORD.search(out):  # all filler: keep the message rather than return nothing
            out = base
        current = self._expand(out)
        if recent and rules.needs_history(out, opened=rules.opens_topic(marked)):
            # the latest of those turns that says something ("ok thanks" does not)
            for i in range(n - 1, n - 1 - len(recent), -1):
                previous = self._content(history[i])
                if previous:
                    # led by the conversation's first question, its topic: a follow-up's
                    # previous turn is often a follow-up itself ("and the second one?")
                    first = self._first_content(history, i) or previous
                    parts = dict.fromkeys(p for p in (first, previous, current) if p)
                    return rules.collapse_runs(" ".join(parts))
        return rules.collapse_runs(current)

    def _first_content(self, history: Sequence[str], end: int) -> str:
        """The earliest of the turns before ``end`` that says something; "" if none does.

        Stops before the previous turn, which is already cleaned: a long one is costly twice.
        """
        for i in range(end):
            turn = history[i]
            if not isinstance(turn, str):
                raise TypeError(f"history items must be str, got {type(turn).__name__}")
            first = self._content(turn)
            if first:
                return first
        return ""

    def _content(self, turn: str) -> str:
        """A previous turn cleaned by rules 1-4; "" if it is only filler or an acknowledgement."""
        out = rules.strip_filler(rules.strip_markup(rules.normalize(turn)), self._terms)
        # a glossary term ("HMM", a title) is content even when it reads like an ack ("hmm")
        if not _HAS_WORD.search(out) or (rules.is_ack(out) and self._expand(out) == out):
            return ""
        if len(out) > _CARRY_CHARS:  # a long earlier turn would bury the follow-up: keep its start
            cut = out.rfind(" ", 0, _CARRY_CHARS + 1)
            if cut <= 0:
                cut = _CARRY_CHARS
            # not through a glossary key: its cut-off start may be another key (สปสช -> สปส)
            for m in self._terms.finditer(out) if self._terms else ():
                if m.end() > cut:
                    cut = m.start() if 0 < m.start() < cut else cut
                    break
            out = out[:cut]
        return self._expand(out)  # after the cut: the limit counts the user's own words


_DEFAULT = Cleaner()


def to_query(
    text: str, *, history: Sequence[str] | None = None, glossary: Mapping[str, str] | None = None
) -> str:
    """Turn one chat message into a search query. Deterministic, no I/O, stdlib only.

    ``history`` is the list of previous user messages, oldest first. ``glossary`` maps an
    abbreviation to its full form; for many calls with the same glossary, build a
    :class:`Cleaner` once instead.
    """
    cleaner = _DEFAULT if glossary is None else Cleaner(glossary)
    return cleaner(text, history=history)


def to_document(text: str) -> str:
    """Normalize a document the same way queries are normalized (rule 1 only).

    Optional: only for users who re-embed their corpus. Queries never depend on it.
    """
    _require_str(text, "to_document")
    return rules.normalize(text)
