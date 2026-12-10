from __future__ import annotations

import pytest

from nrag import Cleaner, clean, clean_document


def test_empty_string_stays_empty():
    assert clean("") == ""
    assert clean("   \n\t ") == ""


@pytest.mark.parametrize("bad", [None, b"x", 42, ["a"]])
def test_non_str_raises_type_error(bad):
    with pytest.raises(TypeError):
        clean(bad)
    with pytest.raises(TypeError):
        clean_document(bad)


def test_clean_document_is_normalize_only():
    assert clean_document("มากกกก **x**") == "มาก **x**"


def test_deterministic():
    q = "สวัสดีครับ ราคาเท่าไหร่ครับ 🙏 goooood"
    assert clean(q) == clean(q)
    assert Cleaner()(q) == clean(q)


def test_public_exports():
    import nrag

    for name in ("clean", "Cleaner", "clean_document"):
        assert name in nrag.__all__
