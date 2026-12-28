"""Case checks. Real spaCy and ERRANT; CoEdIT's beams and scores are given."""

import threading
from types import SimpleNamespace

import errant
import pytest

from tutor.cases import (adds_future, asks_again, find_issues, new_things, odd_reply, past_form, repaired, spelling_fix,
                   third_person, usage_notes)
from tutor.pipeline import Config, Corrector


@pytest.fixture(scope="module")
def annotator():
    return errant.load("en")


@pytest.fixture(scope="module")
def parse(annotator):
    return lambda t: annotator.parse(t, tokenise=True)


@pytest.mark.parametrize("word,fix", [
    ("tooday", "today"), ("brekfast", "breakfast"), ("yesturday", "yesterday"), ("schol", "school"),
    ("recieve", "receive"), ("becuase", "because"), ("goed", "went"), ("odors", None), ("savor", None), ("buyed", "bought"), ("facebook", None),
    ("today", None), ("pho", None), ("homestay", None), ("Hanoi", None), ("banh", None), ("Tooday", None),
])
def test_spelling(word, fix):
    assert spelling_fix(word) == fix


def test_verb_forms():
    assert [past_form(v) for v in ("eat", "study", "play", "stop", "like", "visit")] == \
        ["ate", "studied", "played", "stopped", "liked", "visited"]
    assert [third_person(v) for v in ("go", "study", "have", "eat")] == ["goes", "studies", "has", "eats"]


@pytest.mark.parametrize("text,fixed", [
    ("I eats breakfast.", "I eat breakfast."),
    ("She go to school.", "She goes to school."),
    ("He don't like it.", "He does n't like it."),
    ("Yesterday I eat breakfast.", "Yesterday I ate breakfast."),
    ("I go to school yesterday.", "I went to school yesterday."),
    ("Tomorrow I ate breakfast.", "Tomorrow I will eat breakfast."),
    ("They was happy last night.", "They were happy last night."),
])
def test_clear_errors_are_repaired(parse, text, fixed):
    assert repaired(parse, text).replace(" n't", "n't") == fixed.replace(" n't", "n't")


@pytest.mark.parametrize("text", [
    "Today, I ate breakfast.", "Today, I eat breakfast.", "I am going to London tomorrow.",
    "I eat breakfast every day.", "I think he came yesterday.", "The book I bought yesterday is good.",
    "Yesterday's meeting is on my mind.", "If I went tomorrow, I would be late.",
    "I wanted to go to school yesterday.", "Did you eat breakfast yesterday?", "She has eaten.",
    "I put it here yesterday.", "He can swim.", "My father and I like tea.",
])
def test_correct_sentences_are_left_alone(parse, text):
    assert find_issues(parse(text)) == [] and repaired(parse, text) == text


def test_story_in_the_past_is_not_forced_into_the_present(parse):
    text = "She open her eyes and saw the black sky."
    assert [i.case for i in find_issues(parse(text))] == ["agreement"] and repaired(parse, text) == text


def test_vietnamese_past_marker(parse):
    assert repaired(parse, "I eat breakfast.", vi_past=True) == "I ate breakfast."


def test_notes_when_both_tenses_are_fine(parse):
    for text in ("Today, I ate breakfast.", "Today, I eat breakfast."):
        [note] = usage_notes(parse(text))
        assert "'I ate'" in note and "'I eat'" in note
    assert "will eat" in usage_notes(parse("Tomorrow I eat breakfast."))[0]
    assert usage_notes(parse("Yesterday I ate breakfast.")) == []


def test_new_things(parse):
    said = parse("Today, I ate breakfast.")
    assert new_things(parse("What did you have for breakfast?"), said) == 0
    assert new_things(parse("Did you enjoy the cake?"), said) == 1


# ───────────────────────────── the vote ────────────────────────────────────────
@pytest.fixture
def run(annotator):
    def _run(text, beams, learner=None, **cfg):
        c = Corrector.__new__(Corrector)
        c.cfg, c.annotator = Config(**cfg), annotator
        c.lm = SimpleNamespace(lock=threading.Lock())
        c.candidates = beams if callable(beams) else lambda _: beams
        return c.correct_sentence(text, learner or [(0, len(text))])
    return _run


def test_clear_errors_are_repaired_before_the_beam_search(run):
    seen = []

    def beams(source):
        seen.append(source)
        return [("Today, I ate breakfast.", -0.1)]
    gec = run("tooday, I eats breakfast", beams)
    assert seen == ["today, I eat breakfast"]
    assert gec["corrected"] == "Today, I ate breakfast."
    assert ("tooday", "Today") in [(e["original"], e["correction"]) for e in gec["edits"]]


def test_candidate_with_a_clear_error_loses(run):
    beams = lambda _: [("Yesterday I eat rice.", -0.1), ("Yesterday I ate rice.", -0.2)]
    assert run("Yesterday I eat rice.", beams)["corrected"] == "Yesterday I ate rice."
    assert run("Yesterday I eat rice.", beams, case_penalty=0.0)["corrected"] == "Yesterday I eat rice."


def test_edits_of_translated_words_are_marked(run):
    text = "I go to market"                                   # "market" is our translation
    gec = run(text, [("I go to the market", -0.1)], learner=[(0, 7)])
    assert [(e["correction"], e["origin"]) for e in gec["edits"]] == [("the", "translation")]
    gec = run("she go home", [("she goes home", -0.1)])
    assert [(e["correction"], e["origin"]) for e in gec["edits"]] == [("goes", "learner")]


@pytest.mark.parametrize("text,fixed", [
    ("The project that we didn't finished.", "The project that we didn't finish."),
    ("She does not likes coffee.", "She does not like coffee."),
    ("He didn't went home.", "He didn't go home."),
    ("They don't studied hard.", "They don't study hard."),
    ("I can went there.", "I can go there."),
])
def test_base_form_after_auxiliary(parse, text, fixed):
    assert repaired(parse, text) == fixed


@pytest.mark.parametrize("text", [
    "What he did surprised me.", "We didn't need it.", "I have not finished it.", "He did not read it.",
    "The work we did helped them.", "It must be finished today.", "I didn't feed the cat.",
    "This will not achieved.", "We should used it.",
])
def test_correct_auxiliaries_are_left_alone(parse, text):
    assert repaired(parse, text) == text


@pytest.mark.parametrize("said,fixed,bad", [
    ("We discuss the project", "We will discuss the project", True),
    ("I eat rice.", "I'll eat rice.", True),
    ("Tomorrow I visit her.", "Tomorrow I will visit her.", False),
    ("If it rains, I stay home.", "If it rains, I will stay home.", False),
    ("I will goes there.", "I will go there.", False),
    ("She go home.", "She goes home.", False),
])
def test_adds_future(said, fixed, bad):
    assert adds_future(said, fixed) == bad


def test_future_is_not_invented(run):
    beams = [("We will discuss the project", -0.234), ("We will discuss the project.", -0.324),
             ("We will discuss about the project", -0.403), ("We discuss the project", -0.652)]
    assert run("We discuss about the project", beams)["corrected"] == "We discuss the project"
    assert run("We discuss the project", beams[:2])["corrected"].startswith("We discuss the project")
    gec = run("Tomorrow I visit my grandmother.", [("Tomorrow I will visit my grandmother.", -0.1)])
    assert gec["corrected"] == "Tomorrow I will visit my grandmother."


@pytest.mark.parametrize("said,reply,bad", [
    ("I went to school yesterday.", "What did you do yesterday?", True),
    ("I went to school yesterday.", "What did you do there?", False),
    ("I went to school yesterday.", "What time did you go to school?", False),
    ("I didn't go to school yesterday.", "What did you do yesterday?", False),
    ("If I were rich, I would travel the world.", "What would you do if you were rich?", True),
    ("I have 3 books.", "How many books do you have?", True),
    ("I have 3 books.", "How many do you have?", True), ("I like books.", "How many do you have?", False),
    ("If I were rich, I would travel the world.", "What would you like to do if you were rich?", True),
    ("I have two cats and a dog.", "How many dogs do you have?", True),
    ("I like dogs.", "How many dogs do you have?", False),
    ("She has lived here for ten years.", "How long has she lived here?", True),
    ("I received an email from my teacher.", "Is it from your teacher?", True),
    ("I ate breakfast.", "What did you eat?", False),
    ("I bought two laptops.", "What kind of laptops did you buy?", False),
    ("Can you help me?", "Do you need help?", False),
])
def test_asks_again(parse, said, reply, bad):
    assert asks_again(parse(reply), parse(said)) == bad


@pytest.mark.parametrize("reply,bad", [
    ("Huong is a friend of mine, isn't he?", True), ("Huong is nice, aren't you?", True),
    ("It's a project that I've been working on for a long time.", True), ("Have you been there?", False),
    ("You like tea, don't you?", False), ("It's sunny today, isn't it?", False),
    ("What did you do there?", False),
])
def test_odd_reply(reply, bad):
    assert odd_reply(reply) == bad
