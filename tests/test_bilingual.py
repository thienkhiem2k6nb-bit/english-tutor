import pytest

from tutor.bilingual import from_phrases, full_draft
from tutor.pipeline import build_lid

LID = build_lid()


def draft(text, table=None):
    asked = []

    def translate(texts):
        asked.extend(texts)
        return [table[t] for t in texts]
    out, spans = full_draft(LID(text), translate)
    return out, [out[s:e] for s, e in spans], asked


def test_english_is_not_translated():
    assert draft("I like football") == ("I like football", ["I like football"], [])


def test_vietnamese_only_is_translated_whole():
    vi = "Hôm nay tôi rất mệt"
    assert draft(vi, {vi: "I'm very tired today."}) == ("I'm very tired today.", [], [vi])


@pytest.mark.parametrize("text,table,expected,mine", [
    ("tooday, tôi ate bữa sáng", {"bữa sáng": "Breakfast."}, "tooday, I ate breakfast",
     ["tooday,", "ate"]),
    ("Tôi muốn book một flight ticket to London", {}, "I want to book a flight ticket to London",
     ["book", "flight ticket to London"]),
    ("I like it, nhưng mà đắt quá", {"đắt quá": "It's too expensive."},
     "I like it, but it's too expensive", ["I like it"]),
    ("Bạn có thể help me với bài tập này không?", {"bài tập này": "This exercise."},
     "can you help me with this exercise?", ["help me"]),
    ("Bố tôi work in a bank ở Hà Nội", {"Bố tôi": "My father", "Hà Nội": "Hanoi."},
     "My father work in a bank in Hanoi", ["work in a bank"]),
    ("I lost umbrella của tôi", {}, "I lost my umbrella", ["I lost", "umbrella"]),
    ("Bạn có like football không", {}, "do you like football?", ["like football"]),
    ("Mẹ tôi cook very good, đặc biệt là phở", {"Mẹ tôi": "My mother"},
     "My mother cook very good, especially pho", ["cook very good"]),
])
def test_learner_words_stay_as_typed(text, table, expected, mine):
    out, spans, _ = draft(text, table)
    assert out == expected and spans == mine


def test_phrases():
    assert from_phrases("Tôi không thích") == "I don't like"
    assert from_phrases("tôi xyz") is None


@pytest.mark.parametrize("text,expected", [
    ("We discuss about cái project", "We discuss about the project"),
    ("We finished cái project này yesterday", "We finished this project yesterday"),
    ("We finished cái project của tôi yesterday", "We finished my project yesterday"),
    ("I bought một chiếc car", "I bought a car"),
    ("I read mấy cái email này yesterday", "I read these email yesterday"),
    ("I bought hai cái laptop", "I bought two laptop"),
])
def test_classifier_before_english_noun(text, expected):
    lid = build_lid()(text)
    out, spans = full_draft(lid, lambda ts: ["two" if t == "hai" else "<" + t + ">" for t in ts])
    assert out == expected
    assert all(out[a:b] in text for a, b in spans)      # only the learner's own words


def test_whole_sentence_is_translated_as_a_sentence():
    """Typed in lower case without a full stop, the real translator answers with menu texts."""
    seen = []

    def nbest(text):
        seen.append(text)
        if text != "Cuộc đua championship giờ mới start.":
            return ["Synchronising folder failed: %s:"]
        return ["The championship is now starting.", "The championship race is now starting.",
                "The championship race now starts."]
    lid = build_lid()("cuộc đua championship giờ mới start")
    out, spans = full_draft(lid, lambda ts: ["race" if "đua" in t else "new Time" for t in ts], nbest)
    assert seen == ["Cuộc đua championship giờ mới start."]
    assert "race" in out and "Time" not in out          # "race" is not lost
    assert {out[a:b] for a, b in spans} == {"championship", "start"}


def test_translation_with_our_own_verb_error_comes_last():
    lid = build_lid()("Tôi không understand câu hỏi này")
    out, _ = full_draft(lid, lambda ts: ts, lambda t: ["I'm not understand this question.",
                                                       "I don't understand this question."])
    assert out == "I don't understand this question."


def test_menu_texts_never_reach_the_draft():
    lid = build_lid()("meeting sắp start rồi")
    out, _ = full_draft(lid, lambda ts: ts, lambda t: ["_Other Organiser", "soon"])
    assert "Organiser" not in out


def test_piecewise_translation_keeps_the_name():
    lid = build_lid()("tôi show code cho thầy Peter rồi thầy bấm run")
    def nbest(t):
        return ["and he'll push", "for Peter, and he'll push"] if t.startswith("cho") else ["I"]
    out, _ = full_draft(lid, lambda ts: ts, nbest, ("Peter",))
    assert "Peter" in out


def test_every_sentence_of_a_message_is_translated():
    from tutor.bilingual import draft_by_sentence
    table = {"Tôi like coffee.": "I like coffee.", "Lan cũng vậy.": "So does Lan."}
    out, spans = draft_by_sentence("Tôi like coffee. She likes tea. Lan cũng vậy.", build_lid(),
                                   lambda ts: [table.get(t, t) for t in ts], lambda t: [table.get(t, "")])
    assert out == "I like coffee. She likes tea. So does Lan."
    assert [out[a:b] for a, b in spans] == ["like", "coffee", "She likes tea."]


def test_titles_do_not_end_a_sentence():
    from tutor.bilingual import _SENTENCE_END
    assert len(_SENTENCE_END.split("I met Mr. Peter at 10.30 today. He is nice!")) == 2
