"""ClaudeRewriter with a fake client: no network, no cost."""
import asyncio
import json
from types import SimpleNamespace as NS

import anthropic
import httpx2
import pytest

from tutor.claude_rewriter import ClaudeRewriter, ClaudeUnavailable, missing_names
from tutor.pipeline import Config, TutorPipeline


def answer(english, names=(), mistakes=(), translations=(), stop="end_turn"):
    data = dict(english=english, names=list(names), translations=list(translations),
                mistakes=[dict(zip(("original", "correction", "explanation"), m)) for m in mistakes])
    return NS(stop_reason=stop, usage=NS(input_tokens=1, output_tokens=1),
              content=[NS(type="thinking"), NS(type="text", text=json.dumps(data))])


class FakeClient:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def rewriter(*replies):
    client = FakeClient(*replies)
    return ClaudeRewriter("m", client), client


def status_error(cls, code, text="x"):
    request = httpx2.Request("POST", "https://example.com")
    return cls(text, response=httpx2.Response(code, request=request), body=None)


def test_result_has_the_format_of_the_corrector():
    r, client = rewriter(answer("Yesterday I went to school with Thân.", ["Thân"],
                                [("go", "went", "Có 'hôm qua' nên dùng quá khứ.")],
                                [{"vietnamese": "hôm qua", "english": "Yesterday"}]))
    out = r.rewrite("hôm qua tôi go to school với Thân")
    assert out["corrected"] == "Yesterday I went to school with Thân."
    assert [(e["original"], e["origin"]) for e in out["edits"]] == [("go", "learner"), ("hôm qua", "translation")]
    assert [s["text"] for s in out["segments"] if s["edit"] == 0] == ["went"]
    assert "".join(s["text"] for s in out["segments"]) == out["corrected"]
    assert len(client.calls) == 1


def test_changed_name_is_asked_again():
    r, client = rewriter(answer("Than and Dương left.", ["Thân", "Dương"]),
                         answer("Thân and Dương left.", ["Thân", "Dương"]))
    assert r.rewrite("Thân với Dương left")["corrected"] == "Thân and Dương left."
    assert "Thân" in client.calls[1]["messages"][0]["content"].split("</message>")[1]


def test_name_overlooked_by_claude_is_asked_again():
    r, client = rewriter(answer("The body and Dương left.", ["Dương"]),
                         answer("Thân and Dương left.", ["Thân", "Dương"]))
    assert r.rewrite("Thân và Dương left")["corrected"].startswith("Thân")
    assert len(client.calls) == 2


def test_name_still_changed_is_refused():
    r, _ = rewriter(*[answer("Than left.", ["Thân"])] * 2)
    with pytest.raises(ClaudeUnavailable):
        r.rewrite("Thân left")


def test_missing_names():
    assert missing_names(["khiêm"], "khiêm ơi", "Khiêm!") == []
    assert missing_names(["Lan"], "Lan went", "The plan went") == ["Lan"]
    assert missing_names(["Peter"], "Lan went", "Lan went") == []      # not in the message


@pytest.mark.parametrize("reply", [
    answer("x", stop="refusal"), answer("x", stop="max_tokens"), answer(" "),
    NS(stop_reason="end_turn", usage=NS(input_tokens=1, output_tokens=1), content=[NS(type="text", text="{")]),
    status_error(anthropic.AuthenticationError, 401), status_error(anthropic.RateLimitError, 429),
    status_error(anthropic.InternalServerError, 500),
    anthropic.APITimeoutError(request=httpx2.Request("POST", "https://example.com"))])
def test_every_failure_is_reported_as_unavailable(reply):
    r, _ = rewriter(reply)
    with pytest.raises(ClaudeUnavailable):
        r.rewrite("I go home")


def pipeline(tmp_path, client):
    corrector = NS(parse=None, correct_sentence=lambda draft, *a: {"corrected": "local answer", "edits": []})
    dialogue = NS(grounded_reply=lambda context, text, parse: f"re: {text}")
    return TutorPipeline(Config(dialogue_mode="bilingual", session_db=str(tmp_path / "s.db")),
                         corrector=corrector, dialogue=dialogue, rewriter=ClaudeRewriter("m", client),
                         translator=NS(translate=lambda texts: ["I" for _ in texts]))


def test_pipeline_uses_claude(tmp_path):
    p = pipeline(tmp_path, FakeClient(answer("I went home with Thân.", ["Thân"])))
    out = asyncio.run(p.run_turn("s", "tôi go home với Thân"))
    assert out["full_corrected"] == "I went home with Thân." and out["notice"] is None
    assert out["reply"] == "re: I went home with Thân."


def test_pipeline_falls_back_and_says_so(tmp_path):
    p = pipeline(tmp_path, FakeClient(status_error(anthropic.AuthenticationError, 401)))
    out = asyncio.run(p.run_turn("s", "tôi go home"))
    assert out["full_corrected"] == "local answer" and "API key" in out["notice"]


def test_claude_is_never_the_default(monkeypatch):
    monkeypatch.delenv("BILINGUAL_ENGINE", raising=False)
    assert Config().bilingual_engine == "local"
