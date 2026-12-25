"""3-stage pipeline of the bilingual (VI-EN) speaking tutor.

Stage 1  word-level LID  ->  U_EN (English part of U); U is kept unchanged
Stage 2  A: CoEdIT + N-best edit voting on U_EN   ->  Y_GEC, A
         B: FLAN-T5 on context buffer C + U       ->  Y_chat
            (DIALOGUE_MODE=bilingual: U is put into English first)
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
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional, Sequence

from rank_bm25 import BM25Plus
from wordfreq import word_frequency

from bilingual import to_english
from explain import explain
from lid_module import LIDResult, WordLevelLID
from session_store import SessionStore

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
    edit_mode: str = field(default_factory=lambda: os.getenv("EDIT_MODE", "voting"))   # or "filtering"
    # Not part of Algorithm 1: drop articles / capitals added where Vietnamese was cut out.
    boundary_filter: bool = True
    # Dialogue
    chat_max_input_tokens: int = 384
    chat_max_new_tokens: int = 80
    context_min_words: int = 20
    context_max_words: int = 50
    # "paper": FLAN-T5 reads the raw utterance U, as in the paper (default).
    # "bilingual": U is translated into English before it reaches FLAN-T5.
    dialogue_mode: str = field(default_factory=lambda: os.getenv("DIALOGUE_MODE", "paper"))
    mt_model: str = "Helsinki-NLP/opus-mt-vi-en"
    # The main branch only has an old pickle checkpoint, which can run code when loaded;
    # this commit is Hugging Face's own safetensors conversion.
    mt_revision: str = "0ac68ebfb1aeb7672c18bf2c8610d0f332d7ac2f"
    mt_device: str = os.getenv("MT_DEVICE", "cpu")     # small model; leaves the GPU to the others
    # Conversation history, shared by all workers
    session_db: str = field(default_factory=lambda: os.getenv(
        "SESSION_DB", str(Path(__file__).with_name("sessions.db"))))

    def __post_init__(self):
        if self.edit_mode not in ("filtering", "voting"):
            raise ValueError(f"EDIT_MODE must be 'filtering' or 'voting', not {self.edit_mode!r}")
        if self.dialogue_mode not in ("paper", "bilingual"):
            raise ValueError(f"DIALOGUE_MODE must be 'paper' or 'bilingual', not {self.dialogue_mode!r}")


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


def softmax_weights(scores: Sequence[float], temperature: Optional[float]) -> List[float]:
    """w_k = softmax(z_k / T); ``None`` gives uniform weights."""
    if temperature is None:
        return [1 / len(scores)] * len(scores)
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
               tau: float, mode: str = "voting") -> List[Edit]:
    """Algorithm 1. The pool is E(h_1) for "filtering" and the union of all E(h_k) for
    "voting". S(e) = sum of weights of candidates containing e; keep S(e) >= tau and
    resolve overlaps greedily by (S desc, beam rank asc, position asc)."""
    merged: dict = {}
    for edits, weight in zip(candidate_edits, weights):
        for e in {e.key: e for e in edits}.values():
            if e.key not in merged:
                e.score = 0.0
                merged[e.key] = e
            merged[e.key].score += weight
            merged[e.key].rank = min(merged[e.key].rank, e.rank)

    if mode == "filtering":
        top = {e.key for e in candidate_edits[0]} if candidate_edits else set()
        merged = {k: e for k, e in merged.items() if k in top}
    chosen: List[Edit] = []
    kept = [e for e in merged.values() if e.score >= tau - 1e-9]
    for e in sorted(kept, key=lambda e: (-round(e.score, 6), e.rank, e.start, e.end)):
        if not any(overlaps(e, c) for c in chosen):
            chosen.append(e)
    return sorted(chosen, key=lambda e: (e.start, e.end))


def boundary_tokens(orig_doc, offsets: Sequence[int]) -> set:
    """Char offsets in U_EN -> token indices (len(doc) for the end of U_EN)."""
    return {next((t.i for t in orig_doc if t.idx >= off), len(orig_doc)) for off in offsets}


_ARTICLES = {"a", "an", "the"}


def drop_boundary_artifacts(edits: Sequence[Edit], orig_doc, boundary: set) -> List[Edit]:
    """Remove edits that only exist because Vietnamese words were cut out of U.

    The corrector sees U_EN as a complete sentence, so where Vietnamese was removed it
      * inserts an article the Vietnamese already expressed ("một" flight -> a flight);
      * changes the first letter as if a sentence started there (book -> Book).
    Such edits are dropped at the boundary tokens only. Other edits there are kept, but
    with the learner's casing (go -> Went becomes go -> went). "I" always stays capital.
    Runs before voting, so that candidates differing only in casing vote together.
    """
    out = []
    for e in edits:
        if e.start in boundary and e.pieces:
            insertion = e.start == e.end
            if insertion and e.replacement.lower() in _ARTICLES:
                continue
            word, space = e.pieces[0]
            if word != "I":
                like = "a" if insertion else orig_doc[e.start].text
                like = "i" if like == "I" else like        # capital, but not a sentence start
                if like[0].islower() and word[1:] == word[1:].lower():
                    word = word[0].lower() + word[1:]
                elif like[0].isupper():
                    word = word[0].upper() + word[1:]
                pieces = [(word, space), *e.pieces[1:]]
                e = replace(e, pieces=pieces, replacement=" ".join(t for t, _ in pieces))
            if not insertion and e.replacement == " ".join(t.text for t in orig_doc[e.start:e.end]):
                continue
        out.append(e)
    return out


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


def split_by_runs(orig_doc, edits: Sequence[Edit], run_starts: Sequence[int],
                  boundary: set) -> Optional[List[str]]:
    """Corrected text of every English run of the utterance, or None when an edit
    crosses two runs.

    Any word inserted at a boundary is left out here: in the full utterance the
    Vietnamese word is still present ("tôi" went, not "tôi I went")."""
    starts = [next((t.i for t in orig_doc if t.idx >= off), len(orig_doc)) for off in run_starts]
    if not starts or starts[0] != 0:
        return None
    n, out = len(orig_doc), []
    for a, b in zip(starts, [*starts[1:], n]):
        mine = []
        for e in edits:
            if a <= e.start < b or e.start == b == n:
                if e.start == e.end == a and a in boundary:
                    continue
                if e.end > b:
                    return None
                mine.append(replace(e, start=e.start - a, end=e.end - a))
        out.append(apply_edits(orig_doc[a:b], mine)[0])
    return out


def compose_full_sentence(text: str, spans: Sequence[tuple], corrected: Sequence[str]) -> str:
    """Put each corrected English run back where it was in the utterance; the
    Vietnamese words stay exactly as typed."""
    out = text
    for (s, e), new in reversed(list(zip(spans, corrected))):
        old = text[s:e]
        # The corrector ends U_EN like a sentence; undo that if Vietnamese follows.
        if (new and new[-1] in ".!?" and old[-1:] not in (".", "!", "?")
                and text[e:].strip()):
            new = new[:-1].rstrip()
        out = out[:s] + new + out[e:]
    return out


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
    """Retrieval over the turns of one session: BM25 + recency + importance, 20-50 words.
    The turns themselves are stored in ``SessionStore``."""

    WEIGHTS = {"bm25": 0.5, "recency": 0.3, "importance": 0.2}
    RECENCY_DECAY = 0.7                                 # per turn of age

    def __init__(self, min_words: int = 20, max_words: int = 50, max_turns: int = 100,
                 turns: Sequence = ()):
        self.min_words, self.max_words, self.max_turns = min_words, max_words, max_turns
        self.turns: list = list(turns)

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
        w = self.WEIGHTS
        score = [w["bm25"] * rel[i] + w["recency"] * self.RECENCY_DECAY ** (n - 1 - i)
                 + w["importance"] * self.turns[i].importance for i in range(n)]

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

    def __init__(self, name: str, device: str, **load_args):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        # bfloat16 halves VRAM and, unlike float16, is numerically safe for T5.
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            name, **{k: v for k, v in load_args.items() if k == "revision"})
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            name, dtype=dtype, **load_args).to(device).eval()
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
                early_stopping=True,  # as in the paper's runs
                length_penalty=1.0,  # sequences_scores = sum(logprob) / length
                output_scores=True, return_dict_in_generate=True)
        # A beam without EOS was cut off at max_output_tokens: ERRANT would read the
        # missing tail as deletions, so such candidates must not vote.
        eos = self.lm.model.config.eos_token_id
        finished = (out.sequences == eos).any(dim=1).tolist()
        texts = self.lm.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
        scores = out.sequences_scores.float().tolist()
        return [(t.strip(), s) for t, s, ok in zip(texts, scores, finished) if ok]

    def correct(self, text: str, run_starts: Sequence[int] = (),
                boundaries: Sequence[int] = ()) -> dict:
        """``run_starts`` / ``boundaries``: char offsets in ``text``, see ``LIDResult``."""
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
            boundary = boundary_tokens(orig, boundaries) if self.cfg.boundary_filter else set()
            cand_edits = [drop_boundary_artifacts(c, orig, boundary) for c in cand_edits]
            edits = vote_edits(cand_edits, weights, self.cfg.tau, self.cfg.edit_mode)
            corrected, segments, meta = apply_edits(orig, edits)
        for m in meta:
            m["explanation"] = explain(m["type"], m["original"], m["correction"])
        return {"input": text, "corrected": corrected, "edits": meta, "segments": segments,
                "mode": self.cfg.edit_mode, "runs_corrected": split_by_runs(orig, edits, run_starts, boundary),
                "candidates": [{"text": t, "score": round(s, 4), "weight": round(w, 4)}
                               for t, s, w in zip(texts, scores, weights)]}


class Dialogue:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lm = Seq2Seq(cfg.chat_model, cfg.chat_device)

    GENERATION = {"min_new_tokens": 6, "num_beams": 4, "do_sample": False,
                  "no_repeat_ngram_size": 3,
                  "encoder_no_repeat_ngram_size": 5,    # do not parrot the prompt
                  "repetition_penalty": 1.3}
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
                    **enc, max_new_tokens=self.cfg.chat_max_new_tokens, **self.GENERATION)
            text = self.lm.tokenizer.decode(out[0], skip_special_tokens=True)
        return self.clean(text)

    @classmethod
    def clean(cls, text: str) -> str:
        """Drop speaker labels; replace empty or garbled output (T5's vocabulary
        lacks most Vietnamese letters) with a neutral English follow-up."""
        text = re.sub(r"^\s*(?:(?:Bot|You|Person|User)\s*:\s*)+", "", text).strip()
        # "⁇" is how T5 prints an unknown token; U+FFFD is a decoding failure.
        garbled = any(c.isalpha() and ord(c) > 127 for c in text) or "⁇" in text or "\ufffd" in text
        return cls.FALLBACK if garbled or not text else text


class Translator:
    """Vietnamese -> English (Marian, 72M parameters). Only loaded in bilingual mode."""

    def __init__(self, cfg: Config):
        self.lm = Seq2Seq(cfg.mt_model, cfg.mt_device, revision=cfg.mt_revision,
                          use_safetensors=True)
        self.lm.model.generation_config.max_length = None     # max_new_tokens is used instead

    def translate(self, texts: List[str]) -> List[str]:
        import torch

        with self.lm.lock, torch.inference_mode():
            enc = self.lm.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                                    max_length=256).to(self.lm.device)
            out = self.lm.model.generate(**enc, max_new_tokens=256, num_beams=4, do_sample=False)
            return self.lm.tokenizer.batch_decode(out, skip_special_tokens=True)


# ═══════════════════════════ Stage 3: orchestration ════════════════════════════
class TutorPipeline:
    def __init__(self, cfg: Optional[Config] = None, corrector=None, dialogue=None,
                 translator=None, store: Optional[SessionStore] = None):
        self.cfg = cfg or Config()
        self.store = store or SessionStore(self.cfg.session_db)
        self.lid = build_lid()
        self.corrector = corrector or Corrector(self.cfg)
        self.dialogue = dialogue or Dialogue(self.cfg)
        self.translator = translator
        if self.cfg.dialogue_mode == "bilingual" and translator is None:
            self.translator = Translator(self.cfg)
        # Keeps the turns of a session ordered inside this process. An entry disappears
        # once no request uses it.
        self._locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()

    def reset(self, session_id: str) -> None:
        self.store.delete(session_id)

    def chat(self, session_id: str, lid: LIDResult):
        """Branch B. Returns (Y_chat, C, the user text FLAN-T5 has read)."""
        mode = self.cfg.dialogue_mode
        text = lid.raw_utterance
        if mode == "bilingual":
            text = to_english(lid, self.translator.translate)
        buffer = ContextBuffer(self.cfg.context_min_words, self.cfg.context_max_words,
                               turns=self.store.turns(session_id, mode))
        context = buffer.build(text)
        return self.dialogue.reply(context, text), context, text

    @staticmethod
    async def _timed(fn, *args):
        t0 = time.perf_counter()
        result = await asyncio.to_thread(fn, *args)
        return result, round((time.perf_counter() - t0) * 1000)

    async def run_turn(self, session_id: str, utterance: str) -> dict:
        t0 = time.perf_counter()
        lock = self._locks.get(session_id)
        if lock is None:
            lock = self._locks[session_id] = asyncio.Lock()
        async with lock:
            lid = self.lid(utterance)                  # Stage 1

            async def no_gec():
                return None, 0

            gec_job = (self._timed(self.corrector.correct, lid.isolated_en, lid.en_run_starts,
                                   lid.boundaries)
                       if lid.isolated_en else no_gec())
            chat_job = self._timed(self.chat, session_id, lid)
            # Stages 2 + 3: run in parallel and wait for BOTH (barrier).
            results = await asyncio.gather(gec_job, chat_job, return_exceptions=True)
            for r in results:
                if isinstance(r, BaseException):
                    raise r
            (gec, gec_ms), ((reply, context, chat_input), chat_ms) = results
            # Weighted by the original words: they may state the fact in Vietnamese.
            await asyncio.to_thread(self.store.add, session_id, self.cfg.dialogue_mode,
                                    chat_input, reply, importance(utterance))
        full = None                                    # whole utterance, English corrected
        if gec and gec.get("runs_corrected"):
            full = compose_full_sentence(lid.normalized, lid.en_runs, gec["runs_corrected"])

        return {
            "session_id": session_id,
            "utterance": utterance,
            "u_en": lid.isolated_en,
            "boundaries": lid.boundaries,
            "tokens": [{"token": t.token, "lang": t.lang, "p_en": t.p_en} for t in lid.tokens],
            "full_corrected": full,                      # None when it cannot be rebuilt
            "gec": gec,                                  # None when there is no English
            "reply": reply,
            "context": context,
            "dialogue_mode": self.cfg.dialogue_mode,
            "chat_input": chat_input,                    # what FLAN-T5 read as the user's turn
            "timing_ms": {"gec": gec_ms, "chat": chat_ms,
                          "total": round((time.perf_counter() - t0) * 1000)},
        }


if __name__ == "__main__":
    import json
    import sys
    import uuid

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sentence = " ".join(sys.argv[1:]) or "Tôi muốn book một flight ticket to London"
    result = asyncio.run(TutorPipeline().run_turn(uuid.uuid4().hex, sentence))
    print(json.dumps(result, ensure_ascii=False, indent=2))
