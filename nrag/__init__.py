"""NRAG: rule-based cleaning of chat messages before they are embedded or searched.

Public surface::

    from nrag import to_query, Cleaner, to_document

    query = to_query(user_message, history=earlier_user_messages)  # str -> str
    chunk = to_document(raw_chunk)                              # rule 1 only

No dependencies, no model, no network.
"""

from __future__ import annotations

from .cleaner import Cleaner, to_document, to_query

__version__ = "0.3.0"

__all__ = ["Cleaner", "__version__", "to_document", "to_query"]
