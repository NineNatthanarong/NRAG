from __future__ import annotations

import pytest

from nrag import Cleaner, to_document, to_query


def test_empty_string_stays_empty():
    assert to_query("") == ""
    assert to_query("   \n\t ") == ""


@pytest.mark.parametrize("bad", [None, b"x", 42, ["a"]])
def test_non_str_raises_type_error(bad):
    with pytest.raises(TypeError):
        to_query(bad)
    with pytest.raises(TypeError):
        to_document(bad)


def test_clean_document_is_normalize_only():
    assert to_document("มากกกก **x**") == "มาก **x**"


def test_deterministic():
    q = "สวัสดีครับ ราคาเท่าไหร่ครับ 🙏 goooood"
    assert to_query(q) == to_query(q)
    assert Cleaner()(q) == to_query(q)


def test_public_exports():
    import nrag

    for name in ("to_query", "Cleaner", "to_document"):
        assert name in nrag.__all__
