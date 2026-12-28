"""Fast tests: no model weights needed (spaCy + ERRANT only).  pytest -q"""

import errant
import pytest
from fastapi.testclient import TestClient

from app import create_app
from tutor.pipeline import (Config, ContextBuffer, Dialogue, Edit, TutorPipeline, apply_edits,
                      build_lid, compose_full_sentence, extract_edits, overlaps, softmax_weights,
                      vote_edits)

SAMPLE = "Tôi muốn book một flight ticket to London"


@pytest.fixture(scope="module")
def annotator():
    return errant.load("en")


def run_vote(annotator, source, candidates, weights, tau=0.5):
    orig = annotator.parse(source, tokenise=True)
    edits = [extract_edits(annotator, orig, annotator.parse(c, tokenise=True), r)
             for r, c in enumerate(candidates)]
    return apply_edits(orig, vote_edits(edits, weights, tau))


def test_sample_lid():
    res = build_lid()(SAMPLE)
    assert res.isolated_en == "book flight ticket to London"


def test_softmax():
    w = softmax_weights([-0.1, -0.2, -0.3, -0.9], 0.1)
    assert sum(w) == pytest.approx(1.0)
    assert w[0] > w[1] > w[2] > w[3]


def test_majority_edit_kept_minority_dropped(annotator):
    out, _, edits = run_vote(
        annotator, "She go to school yesterday",
        ["She went to school yesterday", "She went to school yesterday",
         "She goes to the school yesterday"], [0.4, 0.3, 0.3])
    assert out == "She went to school yesterday"
    assert [(e["original"], e["correction"]) for e in edits] == [("go", "went")]
    assert edits[0]["score"] == pytest.approx(0.7)


@pytest.mark.parametrize("source,target", [
    ("book flight ticket to London", "Book a flight ticket to London."),
    ("He don't like it", "He doesn't like it."),
    ("I am agree with you", "I agree with you"),
    ("I go school", "I go to the school"),
    ("hello how are you", "Hello, how are you?"),
])
def test_unanimous_edits_rebuild_candidate(annotator, source, target):
    out, segments, _ = run_vote(annotator, source, [target] * 4, [0.25] * 4)
    assert out == target
    assert "".join(s["text"] for s in segments).strip() == target


def test_nothing_above_tau(annotator):
    out, _, edits = run_vote(annotator, "I has a cat", ["I have a cat", "I had a cat"],
                             [0.4, 0.4])
    assert out == "I has a cat" and edits == []


def test_conflict_prefers_score_then_rank():
    def edit(repl, rank):
        return Edit(1, 2, repl, [(repl, " ")], " ", "R", rank)

    assert vote_edits([[edit("a", 0)], [edit("b", 1)]], [0.5, 0.6], 0.5)[0].replacement == "b"
    assert vote_edits([[edit("a", 0)], [edit("b", 1)]], [0.5, 0.5], 0.5)[0].replacement == "a"
    assert overlaps(edit("a", 0), edit("b", 1))


def test_filtering_pool_is_the_top_beam_only():
    def edit(repl, rank, start=1):
        return Edit(start, start + 1, repl, [(repl, " ")], " ", "R", rank)

    cands = lambda: [[edit("a", 0)], [edit("b", 1), edit("c", 1, 5)], [edit("b", 2), edit("c", 2, 5)]]
    weights = [0.4, 0.3, 0.3]
    assert [e.replacement for e in vote_edits(cands(), weights, 0.4, "voting")] == ["b", "c"]
    # "b" is not in E(h_1), so it can neither be chosen nor win the conflict against "a".
    assert [e.replacement for e in vote_edits(cands(), weights, 0.4, "filtering")] == ["a"]


def test_uniform_weights():
    assert softmax_weights([-1, -9], None) == [0.5, 0.5]


def test_context_buffer_limits():
    buf = ContextBuffer()
    buf.add("My name is Lan and I like football", "Nice to meet you, Lan!")
    for i in range(10):
        buf.add(f"We talked about topic number {i} today", "That sounds interesting, tell me more.")
    ctx = buf.build("Do you remember my name and football?")
    assert 20 <= len(ctx.split()) <= 50
    assert "Lan" in ctx
    assert ContextBuffer().build("hello") == ""


def test_compose_full_sentence():
    text = "Tôi like it nhưng he go home"
    spans = [(4, 11), (18, 28)]
    # A full stop added before Vietnamese text is removed, the last one stays.
    assert compose_full_sentence(text, spans, ["like it.", "he goes home."]) == \
        "Tôi like it nhưng he goes home."


class FakeGec:
    def correct(self, text, run_starts=(), boundaries=()):
        return {"input": text, "corrected": text, "edits": [], "segments": [], "candidates": []}


    def correct_sentence(self, text, learner, vi_past=False, names=()):
        return {**self.correct(text), "corrected": text.replace("tooday", "Today"), "notes": []}

    def parse(self, text):
        return text


class FakeChat:
    def __init__(self):
        self.seen = []

    def reply(self, context, utterance):
        self.seen.append((context, utterance))
        return "ok"


    def grounded_reply(self, context, utterance, parse):
        return self.reply(context, utterance)


def make_app(db, chat, mode="paper", translator=None):
    cfg = Config(dialogue_mode=mode, session_db=str(db))
    return create_app(lambda: TutorPipeline(cfg, FakeGec(), chat, translator))


def post(client, message, session="s"):
    return client.post("/api/chat", json={"message": message, "session_id": session}).json()


def test_api_session_flow(tmp_path):
    chat = FakeChat()
    with TestClient(make_app(tmp_path / "s.db", chat)) as client:
        first, second = post(client, SAMPLE), post(client, "Xin chào")
        assert first["reply"] == "ok" and first["gec"]["input"] == first["u_en"]
        assert second["gec"] is None and SAMPLE in second["context"]
        assert chat.seen[0] == ("", SAMPLE)               # paper mode: FLAN-T5 reads raw U
        assert client.post("/api/chat", json={"message": "   "}).status_code == 422
        assert client.delete("/api/session/s").status_code == 200
        assert post(client, "hello")["context"] == ""
        assert client.get("/").status_code == 200


def test_history_survives_restart_and_is_shared_by_workers(tmp_path):
    db = tmp_path / "s.db"
    with TestClient(make_app(db, FakeChat())) as a, TestClient(make_app(db, FakeChat())) as b:
        post(a, "My name is Lan and I like football")
        assert "Lan" in post(b, "What is my name?")["context"]        # second worker
    with TestClient(make_app(db, FakeChat())) as c:                   # restart
        assert "Lan" in post(c, "What is my name?")["context"]
        assert post(c, "What is my name?", session="other")["context"] == ""


def test_context_limits_after_storage(tmp_path):
    with TestClient(make_app(tmp_path / "s.db", FakeChat())) as client:
        post(client, "My name is Lan and I like football")
        for i in range(12):
            post(client, f"Today we talked about topic number {i} at school with friends")
        ctx = post(client, "Do you remember my name and football?")["context"]
    assert 20 <= len(ctx.split()) <= 50 and "Lan" in ctx


def test_bilingual_mode_feeds_and_stores_english(tmp_path):
    class FakeTranslator:
        def translate(self, texts):
            return ["I am very tired today."]

    chat = FakeChat()
    app = make_app(tmp_path / "s.db", chat, "bilingual", FakeTranslator())
    with TestClient(app) as client:
        post(client, "Hôm nay tôi rất mệt")
        second = post(client, "Why?")
    assert chat.seen[0] == ("", "I am very tired today.")
    assert chat.seen[1][1] == "Why?" and "tired" in second["context"] and "mệt" not in second["context"]


def test_bilingual_chat_answers_the_corrected_whole_sentence(tmp_path):
    class FakeTranslator:
        def translate(self, texts):
            return [{"bữa sáng": "Breakfast."}[t] for t in texts]

    chat = FakeChat()
    with TestClient(make_app(tmp_path / "s.db", chat, "bilingual", FakeTranslator())) as client:
        turn = post(client, "tooday, tôi ate bữa sáng")
    assert turn["draft"] == "tooday, I ate breakfast"
    assert turn["full_corrected"] == turn["chat_input"] == "Today, I ate breakfast"
    assert chat.seen == [("", "Today, I ate breakfast")]


def test_default_mode_and_validation(monkeypatch):
    monkeypatch.delenv("DIALOGUE_MODE", raising=False)
    assert Config().dialogue_mode == "paper" and Config().chat_model == "google/flan-t5-large"
    monkeypatch.setenv("DIALOGUE_MODE", "bilingual")
    assert Config().dialogue_mode == "bilingual"
    with pytest.raises(ValueError):
        Config(dialogue_mode="other")


def test_reply_cleanup():
    assert Dialogue.clean("Bot: Nice to meet you.") == "Nice to meet you."
    assert Dialogue.clean("Hôm có th trnh p.") == Dialogue.FALLBACK
    assert Dialogue.clean("") == Dialogue.FALLBACK
    assert Dialogue.clean("Nice to ⁇ you") == Dialogue.FALLBACK
