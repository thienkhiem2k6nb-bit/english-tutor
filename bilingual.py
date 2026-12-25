"""Code-mixed VI-EN utterance -> English, used before FLAN-T5 in DIALOGUE_MODE=bilingual.

1. No Vietnamese: unchanged.
2. Translate the whole utterance. Good for mostly Vietnamese text, but the translator
   can misread the English words ("book ... flight" -> "a book on a light leaf").
3. If an English word got lost, keep the English runs as typed and convert only the
   Vietnamese segments: phrase table first (the translator is poor on fragments such
   as "tôi muốn"), translator for the rest.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional

from lid_module import EN, VI, LIDResult

# Short fragments around English words; longest match wins.
PHRASES = {
    "tôi": "I", "mình": "I", "em": "I", "bạn": "you", "chúng tôi": "we", "chúng ta": "we",
    "tôi muốn": "I want to", "mình muốn": "I want to", "em muốn": "I want to",
    "tôi cần": "I need to", "mình cần": "I need to", "tôi phải": "I have to",
    "mình phải": "I have to", "tôi thích": "I like", "mình thích": "I like",
    "tôi không": "I don't", "mình không": "I don't", "tôi không thích": "I don't like",
    "mình không thích": "I don't like", "tôi không biết": "I don't know",
    "tôi có": "I have", "mình có": "I have", "tôi có một": "I have a", "tôi đang": "I am",
    "mình đang": "I am", "tôi đã": "I", "tôi sẽ": "I will", "mình sẽ": "I will",
    "tôi là": "I am", "mình là": "I am", "tôi rất": "I am very", "bạn có": "do you",
    "một": "a", "một cái": "a", "một chiếc": "a", "những": "the", "các": "the", "và": "and",
    "với": "with", "nhưng": "but", "nhưng mà": "but", "vì": "because", "hoặc": "or",
    "ở": "in", "đến": "to", "cho": "for", "của tôi": "of mine", "của mình": "of mine",
    "của bạn": "of yours", "này": "this", "rất": "very", "đi": "go to", "không": "not",
    "hôm nay": "today", "hôm qua": "yesterday", "ngày mai": "tomorrow", "tối nay": "tonight",
    "đây là": "this is", "đây là một": "this is a", "trước khi": "before", "sau khi": "after",
}
_MAX_PHRASE = max(len(p.split()) for p in PHRASES)
_WORDS = re.compile(r"[^\W\d_]+")


def from_phrases(segment: str) -> Optional[str]:
    """Greedy longest match; None unless every word of the segment is covered."""
    words = segment.lower().split()
    out, i = [], 0
    while i < len(words):
        for n in range(min(_MAX_PHRASE, len(words) - i), 0, -1):
            hit = PHRASES.get(" ".join(words[i:i + n]))
            if hit:
                out.append(hit)
                i += n
                break
        else:
            return None
    return " ".join(out)


def keeps_english(lid: LIDResult, translation: str) -> bool:
    """Every longer English word is still there (first four letters, so that
    play -> playing counts as kept)."""
    stems = {w.lower()[:4] for w in _WORDS.findall(translation)}
    return all(w.lower()[:4] in stems
               for t in lid.tokens if t.lang == EN for w in _WORDS.findall(t.token) if len(w) >= 4)


def to_english(lid: LIDResult, translate: Callable[[List[str]], List[str]]) -> str:
    """``translate`` maps Vietnamese strings to English strings."""
    text = lid.normalized
    if not any(t.lang == VI for t in lid.tokens):
        return text
    whole = translate([text])[0].strip()
    if whole and keeps_english(lid, whole):
        return whole

    # Alternate English runs (verbatim) with the text between them.
    pieces, pos = [], 0
    for start, end in [*lid.en_runs, (len(text), len(text))]:
        pieces += [("vi", text[pos:start]), ("en", text[start:end])]
        pos = end
    out = ""
    for lang, piece in pieces:
        core = piece.strip(" ,;:.!?…")
        if lang == "vi" and core:
            lead, tail = piece.split(core, 1)
            new = from_phrases(core)
            if new is None:
                new = translate([core])[0].strip().rstrip(".")
                if out.strip() and new[:1].isupper() and not re.match(r"I\b", new) \
                        and (out + lead).rstrip()[-1:] not in ".!?…":
                    new = new[0].lower() + new[1:]
            piece = lead + new + tail
        out += piece
    return " ".join(out.split())
