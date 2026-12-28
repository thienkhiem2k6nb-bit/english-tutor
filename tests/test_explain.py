"""Vietnamese explanations: no model weights needed."""

import pytest

from tutor.explain import explain

TYPES = ["DET", "VERB:TENSE", "VERB:SVA", "VERB:FORM", "VERB:INFL", "VERB", "NOUN:NUM",
         "NOUN:POSS", "NOUN:INFL", "NOUN", "PREP", "PRON", "PUNCT", "ORTH", "SPELL", "MORPH",
         "ADJ", "ADV", "CONJ", "CONTR", "PART", "WO", "OTHER", "UNK"]


@pytest.mark.parametrize("category", TYPES)
@pytest.mark.parametrize("op", ["M", "R", "U"])
def test_every_errant_type_gets_text(category, op):
    text = explain(f"{op}:{category}", "" if op == "M" else "x", "" if op == "U" else "y")
    assert text and "{" not in text


def test_known_cases():
    assert "quá khứ" in explain("R:VERB:TENSE", "go", "went")
    assert "an" in explain("R:DET", "a", "an") and "nguyên âm" in explain("R:DET", "a", "an")
    assert "Thiếu mạo từ" in explain("M:DET", "", "a")
    assert "viết hoa" in explain("R:ORTH", "book", "Book").lower()
    assert "Thiếu dấu câu '.'" in explain("M:PUNCT", "", ".")


def test_unknown_subtype_falls_back_to_parent():
    assert explain("R:VERB:WHATEVER", "a", "b") == explain("R:VERB", "a", "b")
    assert explain("R:NEW:THING", "a", "b")        # generic text, never empty
