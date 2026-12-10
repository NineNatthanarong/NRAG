"""NRAG: rule-based cleaning of chat messages before they are embedded or searched.

Public surface::

    from nrag import clean, Cleaner, clean_document

    query = clean(user_message, history=earlier_user_messages)  # str -> str
    chunk = clean_document(raw_chunk)                           # rule 1 only

No dependencies, no model, no network.
"""

from __future__ import annotations

from .cleaner import Cleaner, clean, clean_document

__version__ = "0.2.1"

__all__ = ["Cleaner", "__version__", "clean", "clean_document"]
