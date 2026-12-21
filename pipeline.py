"""3-stage pipeline of the bilingual (VI-EN) speaking tutor.

Stage 1  word-level LID  ->  U_EN (English part of U); U is kept unchanged
Stage 2  A: CoEdIT + N-best edit voting on U_EN   ->  Y_GEC, A
         B: FLAN-T5 on context buffer C + U       ->  Y_chat
Stage 3  turn-level barrier: both branches finish  ->  (Y_GEC, A, Y_chat)
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence

from rank_bm25 import BM25Plus
from wordfreq import word_frequency

from lid_module import WordLevelLID

logger = logging.getLogger("tutor")


@dataclass
class Config:
    gec_model: str = os.getenv("GEC_MODEL", "grammarly/coedit-large")
    chat_model: str = os.getenv("CHAT_MODEL", "google/flan-t5-large")
    # "auto" = cuda when available. Use CHAT_DEVICE=cpu if the GPU runs out of memory.
    gec_device: str = os.getenv("GEC_DEVICE", "auto")
    chat_device: str = os.getenv("CHAT_DEVICE", "auto")
    # GEC (fixed by the specification)
    gec_prefix: str = "Fix grammatical errors in this sentence: "
    num_beams: int = 4
    num_return_sequences: int = 4
    max_input_tokens: int = 256
    max_output_tokens: int = 128
    temperature: float = 0.1
    tau: float = 0.5
    # Dialogue
    chat_max_input_tokens: int = 384
    chat_max_new_tokens: int = 80
    context_min_words: int = 20
    context_max_words: int = 50


# ═══════════════════════════ Stage 1: word-level LID ═══════════════════════════
class WordfreqBackend:
    """Dictionary evidence: relative corpus frequency of a word in EN vs VI."""

    name = "wordfreq"

    def score_words(self, words: Sequence[str], text: str) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        for w in words:
            low = w.lower().replace("’", "'")
            en, vi = word_frequency(low, "en"), word_frequency(low, "vi")
            out.append(en / (en + vi) if en + vi > 0 else None)
        return out


def build_lid() -> WordLevelLID:
    return WordLevelLID(backend=WordfreqBackend())


# ═══════════════════════ Branch A: N-best edit voting ══════════════════════════
@dataclass
class Edit:
    start: int              # token span [start, end) in U_EN
    end: int
    replacement: str
    pieces: list            # [(text, whitespace)] taken from the candidate
    space_before: str       # candidate whitespace preceding the replacement
    type: str               # ERRANT error type, e.g. M:DET
    rank: int               # best (lowest) beam index proposing the edit
    score: float = 0.0      # S(e)

    @property
    def key(self):
        return self.start, self.end, self.replacement


def softmax_weights(scores: Sequence[float], temperature: float) -> List[float]:
    top = max(scores)
    exps = [math.exp((s - top) / temperature) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def extract_edits(annotator, orig_doc, cand_doc, rank: int) -> List[Edit]:
    """Atomic ERRANT edits. Consecutive insertions at one position are joined,
    otherwise they would look like conflicting edits later on."""
    spans: list = []  # [o_start, o_end, c_start, c_end, type]
    for e in annotator.annotate(orig_doc, cand_doc, merging="all-split"):
        if e.o_str == e.c_str:
            continue
        prev = spans[-1] if spans else None
        if (prev and e.o_start == e.o_end and prev[0] == prev[1] == e.o_start
                and prev[3] == e.c_start):
            prev[3] = e.c_end
            continue
        spans.append([e.o_start, e.o_end, e.c_start, e.c_end, e.type])

    edits = []
    for o_start, o_end, c_start, c_end, etype in spans:
        toks = cand_doc[c_start:c_end]
        edits.append(Edit(
            start=o_start, end=o_end,
            replacement=" ".join(t.text for t in toks),
            pieces=[(t.text, t.whitespace_) for t in toks],
            space_before=cand_doc[c_start - 1].whitespace_ if c_start > 0 else "",
            type=etype, rank=rank,
        ))
    return edits


def overlaps(a: Edit, b: Edit) -> bool:
    a_ins, b_ins = a.start == a.end, b.start == b.end
    if a_ins and b_ins:
        return a.start == b.start
    if a_ins:
        return b.start < a.start < b.end
    if b_ins:
        return a.start < b.start < a.end
    return a.start < b.end and b.start < a.end


def vote_edits(candidate_edits: Sequence[Sequence[Edit]], weights: Sequence[float],
               tau: float) -> List[Edit]:
    """S(e) = sum of weights of candidates containing e; keep S(e) >= tau and
    resolve overlaps greedily by (S desc, beam rank asc, position asc)."""
    merged: dict = {}
    for edits, weight in zip(candidate_edits, weights):
        for e in {e.key: e for e in edits}.values():
            if e.key not in merged:
                e.score = 0.0
                merged[e.key] = e
            merged[e.key].score += weight
            merged[e.key].rank = min(merged[e.key].rank, e.rank)

    chosen: List[Edit] = []
    kept = [e for e in merged.values() if e.score >= tau - 1e-9]
    for e in sorted(kept, key=lambda e: (-round(e.score, 6), e.rank, e.start, e.end)):
        if not any(overlaps(e, c) for c in chosen):
            chosen.append(e)
    return sorted(chosen, key=lambda e: (e.start, e.end))


def apply_edits(orig_doc, edits: Sequence[Edit]):
    """Apply edits to U_EN. Returns (Y_GEC, segments, edit dicts for the UI)."""
    out: list = []  # [text, whitespace, edit_index or None]
    meta = []
    i, pending, n = 0, list(edits), len(orig_doc)
    while i < n or pending:
        if pending and pending[0].start == i:
            e = pending.pop(0)
            idx = len(meta)
            meta.append({"original": orig_doc[e.start:e.end].text, "correction": e.replacement,
                         "score": round(min(e.score, 1.0), 4), "type": e.type,
                         "start": e.start, "end": e.end, "beam_rank": e.rank + 1})
            if out:
                out[-1][1] = e.space_before
            for text, ws in e.pieces:
                out.append([text, ws, idx])
            if not e.pieces:                       # deletion: keep a marker
                out.append(["", "", idx])
            elif e.end < n and not out[-1][1]:
                nxt = orig_doc[e.end].text
                if nxt[0].isalnum() and nxt.lower() != "n't":
                    out[-1][1] = " "
            i = e.end
            continue
        tok = orig_doc[i]
        out.append([tok.text, tok.whitespace_, None])
        i += 1

    segments: list = []
    for k, (text, ws, idx) in enumerate(out):
        if not text and idx is not None:
            segments.append({"text": "", "edit": idx})
            continue
        if segments and segments[-1]["edit"] == idx:
            segments[-1]["text"] += text
        else:
            segments.append({"text": text, "edit": idx})
        if ws:
            nxt_idx = out[k + 1][2] if k + 1 < len(out) else None
            if idx is not None and nxt_idx != idx:
                segments.append({"text": ws, "edit": None})
            else:
                segments[-1]["text"] += ws
    corrected = "".join(s["text"] for s in segments).strip()
    return corrected, segments, meta


# ═════════════════════════ Branch B: context buffer ════════════════════════════
_WORD_RE = re.compile(r"\w+(?:['’]\w+)*")
_IMPORTANT_RE = re.compile(
    r"\b(my name|i am|i'm|i like|i love|i want|i need|i have|i live|i work|"
    r"tên|mình là|tôi là|tôi thích|tôi muốn|tôi cần|tôi sống|tôi làm)\b", re.I)


def importance(text: str) -> float:
    """0..1: personal facts/goals, numbers and proper nouns are worth keeping."""
    score = 0.2
    if _IMPORTANT_RE.search(text):
        score += 0.5
    if re.search(r"\d", text):
        score += 0.15
    if any(w[0].isupper() and w != "I" for w in _WORD_RE.findall(text)[1:]):
        score += 0.15
    return min(score, 1.0)


@dataclass
class Turn:
    user: str
    bot: str
    importance: float = field(default=0.0)


class ContextBuffer:
    """Per-session memory; retrieval = BM25 + recency + importance."""

    def __init__(self, min_words: int = 20, max_words: int = 50, max_turns: int = 100):
        self.min_words, self.max_words, self.max_turns = min_words, max_words, max_turns
        self.turns: List[Turn] = []

    def add(self, user: str, bot: str) -> None:
        self.turns.append(Turn(user, bot, importance(user)))
        del self.turns[:-self.max_turns]

    def build(self, query: str) -> str:
        if not self.turns:
            return ""
        docs = [f"Person: {t.user} You: {t.bot}" for t in self.turns]
        tok = [[w.lower() for w in _WORD_RE.findall(d)] or ["_"] for d in docs]
        raw = BM25Plus(tok).get_scores([w.lower() for w in _WORD_RE.findall(query)] or ["_"])
        lo, hi = min(raw), max(raw)
        rel = [(s - lo) / (hi - lo) if hi > lo else 0.0 for s in raw]
        n = len(docs)
        score = [0.5 * rel[i] + 0.3 * 0.7 ** (n - 1 - i) + 0.2 * self.turns[i].importance
                 for i in range(n)]

        picked, used = {}, 0
        for i in sorted(range(n), key=lambda i: (-score[i], -i)):
            words = docs[i].split()
            room = self.max_words - used
            if len(words) <= room:
                picked[i] = docs[i]
                used += len(words)
            elif used < self.min_words:          # truncate to reach the minimum
                picked[i] = " ".join(words[:room])
                used = self.max_words
            if used >= self.max_words:
                break
        return " ".join(picked[i] for i in sorted(picked))


# ═════════════════════════════════ Models ══════════════════════════════════════
class Seq2Seq:
    """Frozen (eval, no grad) Hugging Face seq2seq model."""

    def __init__(self, name: str, device: str):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        # bfloat16 halves VRAM and, unlike float16, is numerically safe for T5.
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=dtype).to(device).eval()
        self.model.requires_grad_(False)
        self.device = device
        self.lock = threading.Lock()   # one generate() at a time per model
        logger.info("Loaded %s on %s (%s) in %.1fs", name, device, dtype,
                    time.perf_counter() - t0)

    def encode(self, text: str, max_tokens: int):
        return self.tokenizer(text, return_tensors="pt", truncation=True,
                              max_length=max_tokens).to(self.device)


class Corrector:
    def __init__(self, cfg: Config):
        import errant

        self.cfg = cfg
        self.lm = Seq2Seq(cfg.gec_model, cfg.gec_device)
        self.annotator = errant.load("en")     # spaCy en_core_web_sm inside

    def candidates(self, text: str):
        import torch

        cfg = self.cfg
        enc = self.lm.encode(cfg.gec_prefix + text, cfg.max_input_tokens)
        with torch.inference_mode():
            out = self.lm.model.generate(
                **enc, num_beams=cfg.num_beams, num_return_sequences=cfg.num_return_sequences,
                max_new_tokens=cfg.max_output_tokens, do_sample=False,
                length_penalty=1.0,  # sequences_scores = sum(logprob) / length
                output_scores=True, return_dict_in_generate=True)
        # A beam without EOS was cut off at max_output_tokens: ERRANT would read the
        # missing tail as deletions, so such candidates must not vote.
        eos = self.lm.model.config.eos_token_id
        finished = (out.sequences == eos).any(dim=1).tolist()
        texts = self.lm.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
        scores = out.sequences_scores.float().tolist()
        return [(t.strip(), s) for t, s, ok in zip(texts, scores, finished) if ok]

    def correct(self, text: str) -> dict:
        with self.lm.lock:
            beams = self.candidates(text)
            if not beams:                       # too long: leave the text untouched
                return {"input": text, "corrected": text, "edits": [], "candidates": [],
                        "segments": [{"text": text, "edit": None}], "too_long": True}
            texts, scores = zip(*beams)
            weights = softmax_weights(scores, self.cfg.temperature)
            orig = self.annotator.parse(text, tokenise=True)
            cand_edits = [
                extract_edits(self.annotator, orig, self.annotator.parse(t, tokenise=True), rank)
                if t else [] for rank, t in enumerate(texts)]
            edits = vote_edits(cand_edits, weights, self.cfg.tau)
            corrected, segments, meta = apply_edits(orig, edits)
        return {"input": text, "corrected": corrected, "edits": meta, "segments": segments,
                "candidates": [{"text": t, "score": round(s, 4), "weight": round(w, 4)}
                               for t, s, w in zip(texts, scores, weights)]}


class Dialogue:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lm = Seq2Seq(cfg.chat_model, cfg.chat_device)

    FALLBACK = "I didn't quite get that. Could you tell me more in English?"

    def prompt(self, context: str, utterance: str) -> str:
        history = f"{context}\n" if context else ""
        return f"Continue the conversation and ask a follow-up question.\n{history}Person: {utterance}\nYou:"

    def reply(self, context: str, utterance: str) -> str:
        import torch

        with self.lm.lock:
            enc = self.lm.encode(self.prompt(context, utterance), self.cfg.chat_max_input_tokens)
            with torch.inference_mode():
                out = self.lm.model.generate(
                    **enc, max_new_tokens=self.cfg.chat_max_new_tokens, min_new_tokens=6,
                    num_beams=4, do_sample=False, no_repeat_ngram_size=3,
                    encoder_no_repeat_ngram_size=5,   # do not parrot the prompt
                    repetition_penalty=1.3)
            text = self.lm.tokenizer.decode(out[0], skip_special_tokens=True)
        return self.clean(text)

    @classmethod
    def clean(cls, text: str) -> str:
        """Drop speaker labels; replace empty or garbled output (T5's vocabulary
        lacks most Vietnamese letters) with a neutral English follow-up."""
        text = re.sub(r"^\s*(?:(?:Bot|You|Person|User)\s*:\s*)+", "", text).strip()
        garbled = any(c.isalpha() and ord(c) > 127 for c in text)
        return cls.FALLBACK if garbled or not text else text


# ═══════════════════════════ Stage 3: orchestration ════════════════════════════
@dataclass
class Session:
    buffer: ContextBuffer
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class TutorPipeline:
    MAX_SESSIONS = 500

    def __init__(self, cfg: Optional[Config] = None, corrector=None, dialogue=None):
        self.cfg = cfg or Config()
        self.lid = build_lid()
        self.corrector = corrector or Corrector(self.cfg)
        self.dialogue = dialogue or Dialogue(self.cfg)
        self.sessions: "OrderedDict[str, Session]" = OrderedDict()

    def session(self, session_id: str) -> Session:
        s = self.sessions.get(session_id)
        if s is None:
            s = self.sessions[session_id] = Session(ContextBuffer(
                self.cfg.context_min_words, self.cfg.context_max_words))
        self.sessions.move_to_end(session_id)
        while len(self.sessions) > self.MAX_SESSIONS:
            self.sessions.popitem(last=False)
        return s

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    @staticmethod
    async def _timed(fn, *args):
        t0 = time.perf_counter()
        result = await asyncio.to_thread(fn, *args)
        return result, round((time.perf_counter() - t0) * 1000)

    async def run_turn(self, session_id: str, utterance: str) -> dict:
        t0 = time.perf_counter()
        session = self.session(session_id)
        async with session.lock:                       # keep turns of a session ordered
            lid = self.lid(utterance)                  # Stage 1
            context = session.buffer.build(utterance)

            async def no_gec():
                return None, 0

            gec_job = (self._timed(self.corrector.correct, lid.isolated_en)
                       if lid.isolated_en else no_gec())
            chat_job = self._timed(self.dialogue.reply, context, utterance)
            # Stages 2 + 3: run in parallel and wait for BOTH (barrier).
            results = await asyncio.gather(gec_job, chat_job, return_exceptions=True)
            for r in results:
                if isinstance(r, BaseException):
                    raise r
            (gec, gec_ms), (reply, chat_ms) = results
            session.buffer.add(utterance, reply)

        return {
            "session_id": session_id,
            "utterance": utterance,
            "u_en": lid.isolated_en,
            "tokens": [{"token": t.token, "lang": t.lang, "p_en": t.p_en} for t in lid.tokens],
            "gec": gec,                                  # None when there is no English
            "reply": reply,
            "context": context,
            "timing_ms": {"gec": gec_ms, "chat": chat_ms,
                          "total": round((time.perf_counter() - t0) * 1000)},
        }


if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sentence = " ".join(sys.argv[1:]) or "Tôi muốn book một flight ticket to London"
    result = asyncio.run(TutorPipeline().run_turn("cli", sentence))
    print(json.dumps(result, ensure_ascii=False, indent=2))
