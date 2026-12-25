from bilingual import from_phrases, to_english
from pipeline import build_lid

LID = build_lid()


def convert(text, table):
    asked = []

    def translate(texts):
        asked.extend(texts)
        return [table[t] for t in texts]
    return to_english(LID(text), translate), asked


def test_english_is_not_translated():
    assert convert("I like football", {}) == ("I like football", [])


def test_good_whole_translation_is_used():
    vi = "Hôm nay tôi rất mệt"
    assert convert(vi, {vi: "I'm very tired today."})[0] == "I'm very tired today."


def test_lost_english_words_fall_back_to_segments():
    vi = "Tôi muốn book một flight ticket to London"
    out, _ = convert(vi, {vi: "I'd like to start a book on a light leaf to London."})
    assert out == "I want to book a flight ticket to London"


def test_unknown_segment_goes_to_the_translator():
    vi = "I like it, nhưng mà đắt quá"
    out, asked = convert(vi, {vi: "nonsense", "nhưng mà đắt quá": "But it's too expensive."})
    assert out == "I like it, but it's too expensive"
    assert asked == [vi, "nhưng mà đắt quá"]


def test_phrases():
    assert from_phrases("Tôi không thích") == "I don't like"
    assert from_phrases("tôi xyz") is None
