import pytest

from tutor.bilingual import full_draft
from tutor.meaning import changes_meaning, faithful, restore
from tutor.pipeline import build_lid


@pytest.mark.parametrize("u,en,out,ok", [
    ("Cái laptop này is too đắt for me", "laptop is too for me", "This laptop is too expensive for me", True),
    ("Em gái mình want to become a bác sĩ", "want to become a", "My sister wants to see a doctor.", False),
    ("Tôi không understand", "understand", "I understand.", False),
    ("Tôi understand", "understand", "I don't understand.", False),
    ("She always đi học", "She always", "He always goes to school.", False),
    ("Giáo viên said we must học", "said we must", "The teacher said we should study.", False),
    ("Could you nói chậm hơn?", "Could you", "Isn't it easier if you could talk slower?", False),
    ("Mẹ của Lan is a doctor", "is a doctor", "Lan is a doctor", False),
    ("Mẹ của Lan is a doctor", "is a doctor", "Lan's mother is a doctor", True),
    ("Bạn có like it không?", "like it", "Do you like it?", True),
    ("Hôm qua I buyed sách", "I buyed", "Yesterday I bought books.", True),
])
def test_faithful(u, en, out, ok):
    assert faithful(u, en, out) == ok


def test_restore_keeps_the_learners_mistakes_visible():
    out, spans = restore("thinks is very", "I think English is very important")
    assert out == "I thinks English is very important"
    assert [out[a:b] for a, b in spans] == ["thinks", "is", "very"]


@pytest.mark.parametrize("etype,o,c,bad", [
    ("R:VERB:TENSE", "go", "went", False), ("M:DET", "", "the", False), ("R:VERB", "make", "do", False),
    ("M:VERB", "", "want", True), ("U:NOUN", "session", "", True), ("M:ADV", "", "not", True),
])
def test_changes_meaning(etype, o, c, bad):
    assert changes_meaning(etype, o, c) == bad


def test_unfaithful_translation_falls_back_to_supported_pieces():
    table = {"Em gái mình want to become a bác sĩ": ["My sister wants to see a doctor."],
             "Em gái mình": ["My sister."], "bác sĩ": ["I'm sorry, doctor.", "Yes, doctor."]}
    out, _ = full_draft(build_lid()("Em gái mình want to become a bác sĩ"), lambda ts: ts, lambda t: table[t.rstrip(".")])
    assert out == "My sister want to become a doctor"
