"""3-stage pipeline of the bilingual (VI-EN) speaking tutor.

Stage 1  word-level LID  ->  U_EN (English part of U); U is kept unchanged
Stage 2  A: CoEdIT + N-best edit voting on U_EN   ->  Y_GEC, A
         B: FLAN-T5 on context buffer C + U       ->  Y_chat
Stage 3  turn-level barrier: both branches finish  ->  (Y_GEC, A, Y_chat)

DIALOGUE_MODE=bilingual replaces stage 2 by a whole-sentence version: U is put into English
with the learner's own words kept, corrected with the case checks of ``cases.py`` in the
vote, and FLAN-T5 answers the corrected sentence (so B runs after A).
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

from tutor.bilingual import draft_by_sentence
from tutor.cases import (Issue, adds_future, asks_again, find_issues, new_things, odd_reply, repaired,
                   spelling_fix, usage_notes)
from tutor.claude_rewriter import ClaudeRewriter, ClaudeUnavailable
from tutor.explain import explain
from tutor.lid_module import EN, VI, LIDResult, WordLevelLID, strip_diacritics
from tutor.meaning import changes_meaning
from tutor.names import mask_names, respell, unmask
from tutor.session_store import SessionStore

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
    # Bilingual mode only: subtracted from z_k for every clear error (cases.py) that
    # candidate k still contains.
    case_penalty: float = 0.5
    # Dialogue
    chat_max_input_tokens: int = 384
    chat_max_new_tokens: int = 80
    context_min_words: int = 20
    context_max_words: int = 50
    # "paper": FLAN-T5 reads the raw utterance U, as in the paper (default).
    # "bilingual": U becomes one English sentence, is corrected, then answered.
    dialogue_mode: str = field(default_factory=lambda: os.getenv("DIALOGUE_MODE", "paper"))
    # Bilingual mode, who writes the English sentence. "local": MarianMT + CoEdIT.
    # "claude": the Claude API (sends the message to Anthropic, costs money), "local" as backup.
    bilingual_engine: str = field(default_factory=lambda: os.getenv("BILINGUAL_ENGINE", "local"))
    claude_model: str = field(default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"))
    mt_model: str = "Helsinki-NLP/opus-mt-vi-en"
    # The main branch only has an old pickle checkpoint, which can run code when loaded;
    # this commit is Hugging Face's own safetensors conversion.
    mt_revision: str = "0ac68ebfb1aeb7672c18bf2c8610d0f332d7ac2f"
    mt_device: str = os.getenv("MT_DEVICE", "cpu")     # small model; leaves the GPU to the others
    # Conversation history, shared by all workers
    session_db: str = field(default_factory=lambda: os.getenv(
        "SESSION_DB", str(Path(__file__).resolve().parent.parent / "sessions.db")))

    def __post_init__(self):
        if self.edit_mode not in ("filtering", "voting"):
            raise ValueError(f"EDIT_MODE must be 'filtering' or 'voting', not {self.edit_mode!r}")
        if self.dialogue_mode not in ("paper", "bilingual"):
            raise ValueError(f"DIALOGUE_MODE must be 'paper' or 'bilingual', not {self.dialogue_mode!r}")
        if self.bilingual_engine not in ("local", "claude"):
            raise ValueError(f"BILINGUAL_ENGINE must be 'local' or 'claude', not {self.bilingual_engine!r}")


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

    def parse(self, text: str):
        with self.lm.lock:
            return self.annotator.parse(text, tokenise=True)

    def correct_sentence(self, text: str, learner: Sequence[tuple], vi_past: bool = False,
                         names: Sequence[str] = ()) -> dict:
        """Whole-sentence correction. ``learner``: char spans of ``text`` typed by the learner,
        the rest is our translation. ``names``: words no edit may touch.

        Clear errors (cases.py) are repaired before the beam search: CoEdIT is easily thrown
        off by them ("tooday" -> "Too today" / "Yesterday"). All edits are still measured
        against the learner's text, and z_k is lowered for every clear error left in h_k."""
        def parse(t):
            return self.annotator.parse(t, tokenise=True)

        with self.lm.lock:
            orig = parse(text)
            mine = [any(t.idx < e and s < t.idx + len(t) for s, e in learner) for t in orig]
            # A capital inside the sentence marks a name; the first word is checked anyway.
            misspelled = {t.lower_ for t, own in zip(orig, mine)
                          if own and spelling_fix(t.text if t.i else t.lower_)}
            source = repaired(parse, text, misspelled, vi_past)
            beams = self.candidates(source)
            if not beams:
                return {"input": text, "corrected": text, "edits": [], "candidates": [],
                        "segments": [{"text": text, "edit": None}], "too_long": True, "notes": []}
            docs = [parse(t) for t, _ in beams]
            issues = [find_issues(d, misspelled, vi_past) for d in docs]
            for (t, _), found in zip(beams, issues):
                if adds_future(text, t):                # "We discuss" is not "We will discuss"
                    found.append(Issue("future", 0))
            z = [s - self.cfg.case_penalty * len(i) for (_, s), i in zip(beams, issues)]
            order = sorted(range(len(beams)), key=lambda k: -z[k])     # h_1 = best after the checks
            weights = softmax_weights([z[k] for k in order], self.cfg.temperature)
            cand_edits = [extract_edits(self.annotator, orig, docs[k], rank) if beams[k][0] else []
                          for rank, k in enumerate(order)]
            cand_edits = [[e for e in c if not changes_meaning(
                e.type, orig[e.start:e.end].text, e.replacement)
                and not (e.start == e.end and adds_future(text, e.replacement))
                and not any(t.text in names and t.text not in e.replacement.split()
                            for t in orig[e.start:e.end])] for c in cand_edits]
            edits = vote_edits(cand_edits, weights, self.cfg.tau, self.cfg.edit_mode)
            corrected, segments, meta = apply_edits(orig, edits)
            notes = usage_notes(parse(corrected))
        n = len(orig)
        for m in meta:
            a, b = m["start"], m["end"]
            # An insertion is the learner's omission between two of their own words, or next
            # to one when it completes a verb (I [will] eat).
            sides = [mine[i] for i in (a - 1, a) if 0 <= i < n]
            own = any(mine[a:b]) if b > a else any(sides) if ":VERB" in m["type"] else all(sides)
            m["origin"] = "learner" if own else "translation"
            m["explanation"] = explain(m["type"], m["original"], m["correction"])
        return {"input": text, "corrected": corrected, "edits": meta, "segments": segments,
                "mode": self.cfg.edit_mode, "notes": notes,
                "source": source,                        # what CoEdIT has read
                "candidates": [{"text": beams[k][0], "score": round(beams[k][1], 4),
                                "weight": round(w, 4), "issues": [i.case for i in issues[k]]}
                               for k, w in zip(order, weights)]}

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
    GROUNDED = "I see. Can you tell me more about it?"        # also fits bad news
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

    def grounded_reply(self, context: str, utterance: str, parse) -> str:
        """Best of the 4 beams that names nothing the learner did not mention, does not ask what
        they have just said and claims no acquaintance; a neutral question when none is left."""
        import torch

        with self.lm.lock:
            enc = self.lm.encode(self.prompt(context, utterance), self.cfg.chat_max_input_tokens)
            with torch.inference_mode():
                out = self.lm.model.generate(**enc, max_new_tokens=self.cfg.chat_max_new_tokens,
                                             num_return_sequences=4, **self.GENERATION)
            texts = self.lm.tokenizer.batch_decode(out, skip_special_tokens=True)
        said = parse(utterance)
        known = [said, parse(context)]
        for text in map(self.clean, texts):
            if text == self.FALLBACK or odd_reply(text):
                continue
            doc = parse(text)
            if not new_things(doc, *known) and not asks_again(doc, said):
                return text
        return self.GROUNDED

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

    def nbest(self, text: str, n: int = 8) -> List[str]:
        import torch

        with self.lm.lock, torch.inference_mode():
            enc = self.lm.encode(text, 256)
            limit = 2 * enc.input_ids.shape[1] + 20
            out = self.lm.model.generate(**enc, max_new_tokens=limit, num_beams=n,
                                         num_return_sequences=n, do_sample=False,
                                         no_repeat_ngram_size=3)       # "wake up, wake up, ..."
            return self.lm.tokenizer.batch_decode(out, skip_special_tokens=True)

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
                 translator=None, store: Optional[SessionStore] = None, rewriter=None):
        self.cfg = cfg or Config()
        self.store = store or SessionStore(self.cfg.session_db)
        self.lid = build_lid()
        self.corrector = corrector or Corrector(self.cfg)
        self.dialogue = dialogue or Dialogue(self.cfg)
        self.translator = translator
        if self.cfg.dialogue_mode == "bilingual" and translator is None:
            self.translator = Translator(self.cfg)
        self.rewriter = rewriter
        if (self.cfg.dialogue_mode, self.cfg.bilingual_engine) == ("bilingual", "claude") \
                and rewriter is None:
            self.rewriter = ClaudeRewriter(self.cfg.claude_model)
        # Keeps the turns of a session ordered inside this process. An entry disappears
        # once no request uses it.
        self._locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()

    def reset(self, session_id: str) -> None:
        self.store.delete(session_id)

    def correct_whole(self, lid: LIDResult):
        """Bilingual mode, branch A. Returns (Y_GEC or None, the draft in English)."""
        vi_past = any(t.lang == VI and t.token.lower() == "đã" for t in lid.tokens)
        masked, names = mask_names(lid.normalized)      # Hoa must not become "flower"
        # "đã acknowledged": the English verb follows; "đã" alone became "whoa, whoa, whoa".
        for t, following in zip(lid.tokens, lid.tokens[1:]):
            if t.token.lower() == "đã" and following.lang == EN and "chưa" not in masked.lower():
                masked = re.sub(rf"\bđã\s+(?={re.escape(following.token)})", "", masked, flags=re.I)
        # A lone "hoa" that is no name: without marks the LID takes it for English.
        masked = re.sub(r"\bhoa\b(?=\s*(?:[.,!?]|$|[a-z]+\b))", "flowers", masked)
        draft, learner = draft_by_sentence(masked, self.lid, self.translator.translate,
                                           getattr(self.translator, "nbest", None), tuple(names))
        if not learner or not draft:                    # nothing of the learner's to correct
            return None, unmask(draft, names)
        gec = self.corrector.correct_sentence(draft, learner, vi_past, tuple(names))
        return unmask(gec, names), unmask(draft, names)

    def english_sentence(self, lid: LIDResult):
        """Bilingual mode, branch A with the chosen engine. Returns (Y_GEC or None, draft,
        notice for the learner or None)."""
        notice = None
        if self.rewriter is not None:
            try:
                gec = self.rewriter.rewrite(lid.raw_utterance)
                return gec, gec["corrected"], None
            except ClaudeUnavailable as exc:
                logger.warning("Claude not used, falling back to the local models: %s", exc)
                notice = f"Không dùng được Claude ({exc}). Câu này do mô hình trên máy sửa, có thể kém tự nhiên."
        return (*self.correct_whole(lid), notice)

    def chat(self, session_id: str, text: str):
        """Branch B. ``text``: the user's turn as FLAN-T5 reads it. Returns (Y_chat, C)."""
        mode = self.cfg.dialogue_mode
        buffer = ContextBuffer(self.cfg.context_min_words, self.cfg.context_max_words,
                               turns=self.store.turns(session_id, mode))
        context = buffer.build(text)
        if mode == "bilingual":
            reply = self.dialogue.grounded_reply(strip_diacritics(context), strip_diacritics(text),
                                                 self.corrector.parse)
            return respell(reply, context, text), context
        return self.dialogue.reply(context, text), context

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
            notice = None

            if self.cfg.dialogue_mode == "bilingual":
                # The tutor answers the corrected sentence, so the branches run in turn.
                (gec, draft, notice), gec_ms = await self._timed(self.english_sentence, lid)
                chat_input = gec["corrected"] if gec else draft
                (reply, context), chat_ms = await self._timed(self.chat, session_id, chat_input)
            else:
                async def no_gec():
                    return None, 0

                draft, chat_input = None, lid.raw_utterance
                gec_job = (self._timed(self.corrector.correct, lid.isolated_en, lid.en_run_starts,
                                       lid.boundaries)
                           if lid.isolated_en else no_gec())
                chat_job = self._timed(self.chat, session_id, chat_input)
                # Stages 2 + 3: run in parallel and wait for BOTH (barrier).
                results = await asyncio.gather(gec_job, chat_job, return_exceptions=True)
                for r in results:
                    if isinstance(r, BaseException):
                        raise r
                (gec, gec_ms), ((reply, context), chat_ms) = results
            # Weighted by the original words: they may state the fact in Vietnamese.
            await asyncio.to_thread(self.store.add, session_id, self.cfg.dialogue_mode,
                                    chat_input, reply, importance(utterance))
        # Bilingual mode: the corrected English sentence. Paper mode: the utterance with its
        # English part corrected, None when it cannot be rebuilt.
        full = chat_input if draft is not None else None
        if draft is None and gec and gec.get("runs_corrected"):
            full = compose_full_sentence(lid.normalized, lid.en_runs, gec["runs_corrected"])

        return {
            "session_id": session_id,
            "utterance": utterance,
            "u_en": lid.isolated_en,
            "boundaries": lid.boundaries,
            "tokens": [{"token": t.token, "lang": t.lang, "p_en": t.p_en} for t in lid.tokens],
            "draft": draft,                              # U in English, learner's words kept
            "full_corrected": full,
            "gec": gec,                                  # None when there is no English
            "notice": notice,                            # Claude was not available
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
