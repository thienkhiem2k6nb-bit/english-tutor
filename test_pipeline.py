"""Fast tests: no model weights needed (spaCy + ERRANT only).  pytest -q"""

import errant
import pytest
from fastapi.testclient import TestClient

from app import create_app
from pipeline import (ContextBuffer, Dialogue, Edit, TutorPipeline, apply_edits, build_lid,
                      extract_edits, overlaps, softmax_weights, vote_edits)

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


def test_context_buffer_limits():
    buf = ContextBuffer()
    buf.add("My name is Lan and I like football", "Nice to meet you, Lan!")
    for i in range(10):
        buf.add(f"We talked about topic number {i} today", "That sounds interesting, tell me more.")
    ctx = buf.build("Do you remember my name and football?")
    assert 20 <= len(ctx.split()) <= 50
    assert "Lan" in ctx
    assert ContextBuffer().build("hello") == ""


class FakeGec:
    def correct(self, text):
        return {"input": text, "corrected": text, "edits": [], "segments": [], "candidates": []}


class FakeChat:
    def reply(self, context, utterance):
        return "ok"


def test_api_session_flow():
    app = create_app(lambda: TutorPipeline(corrector=FakeGec(), dialogue=FakeChat()))
    with TestClient(app) as client:
        first = client.post("/api/chat", json={"message": SAMPLE, "session_id": "s"}).json()
        second = client.post("/api/chat", json={"message": "Xin chào", "session_id": "s"}).json()
        assert first["reply"] == "ok" and first["gec"]["input"] == first["u_en"]
        assert second["gec"] is None and SAMPLE in second["context"]
        assert client.post("/api/chat", json={"message": "   "}).status_code == 422
        assert client.delete("/api/session/s").status_code == 200
        assert client.get("/").status_code == 200


def test_reply_cleanup():
    assert Dialogue.clean("Bot: Nice to meet you.") == "Nice to meet you."
    assert Dialogue.clean("Hôm có th trnh p.") == Dialogue.FALLBACK
    assert Dialogue.clean("") == Dialogue.FALLBACK
