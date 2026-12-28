"""Keep what the learner meant (DIALOGUE_MODE=bilingual).

``faithful``   a whole-sentence translation still says everything the learner said in English
``restore``    puts the learner's own forms back into it, so that their errors stay visible
``changes_meaning``  an edit of the corrector that adds or drops content instead of fixing it
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import List, Sequence, Tuple

from tutor.cases import _BASE, spelling_fix

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+(?:[.,:]\d+)*")
_PERSON = {w: k for k, ws in {
    "1": "i me my mine myself", "2": "you your yours yourself", "he": "he him his himself",
    "she": "she her hers herself", "we": "we us our ours ourselves",
    "they": "they them their theirs themselves"}.items() for w in ws.split()}
_BE = set("am is are was were be been being".split())
_FUNCTION = set("""a an the this that these those it its to of in on at by for from with as and or but so
than then there here do does did done have has had will would shall can some any
very too also just o'clock please about into up down out off much many lot more most if when while
because what who where why how which not no never one ones""".split()) | _BE
_NEGATION = re.compile(r"n['’]t\b|\b(?:not|no|never|nothing|nobody|none|without|cannot|cant|dont|doesnt|didnt|unable|unwell)\b", re.I)
_VI_NEGATION = re.compile(r"\b(?:không|chưa|chẳng|đừng|chả|khỏi)\b", re.I)


# Relatives the translation must mention: "Mẹ của Lan is a doctor" is not "Lan is a doctor".
_KIN = {"mẹ": "mother mom mum mama", "bố": "father dad daddy", "vợ": "wife", "chồng": "husband",
        "con trai": "son sons boy", "con gái": "daughter daughters girl",
        "anh trai": "brother brothers", "em trai": "brother brothers",
        "chị gái": "sister sisters", "em gái": "sister sisters"}


def words(text: str) -> List[str]:
    return _WORD.findall(text.replace("’", "'"))


def _stem(word: str) -> str:
    low = word.lower()
    low = spelling_fix(low) or low
    if low in _BE:
        return "be"
    low = re.sub(r"(?:n't|'s|'m|'re|'ve|'ll|'d)$", "", low)
    low = _BASE.get(low, low)
    for end in ("ing", "ied", "ies", "ed", "es", "s", "ly", "e", "y"):
        if low.endswith(end) and len(low) - len(end) >= 3:
            low = low[:-len(end)]
            break
    return re.sub(r"([^aeiou])\1$", r"\1", low.rstrip("e") or low)


def _content(text: str) -> set:
    return {_stem(w) for w in words(text) if w.lower() not in _FUNCTION and w.lower() not in _PERSON
            and "'" not in w}


def content_words(text: str) -> set:
    return {w.lower() for w in words(text) if w.lower() not in _FUNCTION and w.lower() not in _PERSON
            and "'" not in w}


def faithful(utterance: str, english_part: str, translation: str) -> bool:
    """Every content word and person of the learner's English is still there, and negation is
    neither lost nor invented."""
    if any(ord(c) > 127 and c.isalpha() for c in translation) or not translation:
        return False
    said_words = {re.sub(r"'s$", "", w.lower()) for w in words(translation)}
    for vi, en in _KIN.items():
        if re.search(rf"\b{vi}\b", utterance, re.I) and not said_words & set(en.split()) \
                and not (vi in {"mẹ", "bố"} and "parents" in said_words):
            return False
    if not _content(english_part) <= {_stem(w) for w in words(translation)}:
        return False
    people = {_PERSON[w.lower()] for w in words(english_part) if w.lower() in _PERSON}
    people |= {"1" for w in words(english_part) if w.lower().startswith("i'")}
    said = {_PERSON.get(re.split("'", w.lower())[0]) for w in words(translation)}
    if not people <= said:
        return False
    # The last word of "Bạn có ... không?" / "Bạn ... chưa?" asks, it does not deny.
    asked = re.sub(r"\b(?:không|chưa)\s*\?+\s*$", "", utterance, flags=re.I)
    negative = bool(_NEGATION.search(english_part) or _VI_NEGATION.search(asked))
    return negative == bool(_NEGATION.search(translation))


def restore(english_part: str, translation: str) -> Tuple[str, List[Tuple[int, int]]]:
    """(translation with the learner's forms, their char spans). "I think English ..." with the
    learner's "thinks" -> "I thinks English ..."."""
    mine = words(english_part)
    found = list(_WORD.finditer(translation))
    theirs = [m.group(0) for m in found]
    blocks = SequenceMatcher(None, [_stem(w) for w in mine], [_stem(w) for w in theirs],
                             autojunk=False).get_matching_blocks()
    out, spans, pos = "", [], 0
    for i, j, n in blocks:
        for k in range(n):
            m, word = found[j + k], mine[i + k]
            if i + k == 0 and m.start() and len(word) > 1 and word.islower() \
                    and m.group(0) == word.capitalize():
                pass                                    # capital added for the translator only
            elif m.group(0).lower() == word.lower() or "'" in m.group(0) + word:
                word = m.group(0)
            out += translation[pos:m.start()]
            spans.append((len(out), len(out) + len(word)))
            out += word
            pos = m.end()
    return out + translation[pos:], spans


def changes_meaning(etype: str, original: str, correction: str) -> bool:
    """The edit adds or drops a content word, a person or a negation. Another form of the same
    word and one word for another (word choice) are fine."""
    if etype.endswith((":SPELL", ":WO", ":ORTH", ":PUNCT")) and original and correction:
        return False
    if bool(_NEGATION.search(original)) != bool(_NEGATION.search(correction)):
        return True
    if original and correction and len(words(original)) == len(words(correction)):
        return False
    return len(_content(original)) != len(_content(correction))
