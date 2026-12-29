"""Code-mixed VI-EN utterance -> one English sentence (DIALOGUE_MODE=bilingual).

The learner's English words are kept exactly as typed, in place, so that the corrector can
still see the mistakes in them. The whole utterance is translated, because fragments lose their
meaning ("đắt" alone -> "high"); a translation that drops or changes something the learner
said ("book ... flight" -> "a book on a light leaf") is refused, see ``meaning.py``. If all
are refused, only the Vietnamese between the English words is translated. Common fragments come from a phrase table, because the translator
is poor on pieces such as "tôi muốn"; the translator does the rest.
"""

from __future__ import annotations

import re
from typing import Callable, List, Mapping, Optional, Sequence, Tuple

from tutor.cases import _PAST
from tutor.lid_module import VI, LIDResult
from tutor.meaning import content_words, faithful, restore, words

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
    "tôi rất thích": "I really like", "mình rất thích": "I really like", "rất thích": "really like",
    "đặc biệt là": "especially", "có thể": "can", "tôi có thể": "I can", "mình có thể": "I can",
    "bạn có thể": "you can", "phở": "pho", "bánh mì": "banh mi", "bún chả": "bun cha", "áo dài": "ao dai", "tết": "Tet",
    "đây là": "this is", "đây là một": "this is a", "trước khi": "before", "sau khi": "after",
}
PHRASES |= {
    "cô ấy": "she", "chị ấy": "she", "bà ấy": "she", "anh ấy": "he", "ông ấy": "he", "họ": "they",
    "chúng nó": "they", "nó": "it", "chúng mình": "we",
    "bạn tôi": "my friend", "bạn mình": "my friend", "bạn của tôi": "my friend",
    "khi": "when", "nếu": "if", "nên": "so", "tại sao": "why", "rằng": "that", "từ": "from",
    "của": "of", "trong": "in", "trên": "on", "lúc": "at", "vào": "on", "về": "about",
    "phải": "to have to", "để": "to", "cũng": "also", "vẫn": "still", "thường": "usually",
    "luôn": "always", "được": "for", "có rất nhiều": "there are a lot of", "có nhiều": "there are many",
    "rất nhiều": "a lot of", "nhiều": "many", "quá nhiều": "too much", "công việc": "work",
    "tuần trước": "last week", "tuần sau": "next week", "tháng trước": "last month",
    "tháng sau": "next month", "năm ngoái": "last year", "năm sau": "next year",
    "tối qua": "last night", "sáng nay": "this morning", "chiều nay": "this afternoon",
    "bây giờ": "now", "mỗi ngày": "every day", "hàng ngày": "every day", "suốt ngày": "all day",
    "tốt hơn": "better than", "không khỏe": "not well",
    "mà": "that", "tôi và bạn tôi": "my friend and I", "tôi và bạn của tôi": "my friend and I",
    "mình và bạn mình": "my friend and I", "mình và bạn của mình": "my friend and I",
}
# Classifiers in front of the learner's noun ("cái project"). They have no English word of their
# own; alone in the translator "cái" became "what's that?".
_CLASSIFIERS = set("cái chiếc con bài quyển cuốn bức tấm tờ căn ngôi cây bộ cuộc".split())
_MANY = set("hai ba bốn năm sáu bảy tám chín mười mấy vài nhiều mỗi từng".split())
_DEMONSTRATIVE = {"này": "this", "đó": "that", "kia": "that", "ấy": "that"}
_POINTED = re.compile(rf"^\s*({'|'.join(_DEMONSTRATIVE)})(?!\w)", re.I)
# English words that cannot open a noun phrase: in "bài is hard" bài is a noun, not a classifier.
_NOT_NOUN = set("""is are was were am be been has have had do does did don't doesn't didn't will would can
can't could should must may might and or but so because if when to of in on at for with from i you he
she it we they a an the this that my your his her our their not""".split())
# Linking words at the end of a segment belong to the English that follows.
_LINKS = {"để": "to", "và": "and", "nhưng": "but", "vì": "because", "hoặc": "or"}
# Function words that may be split off a longer segment; only the rest is machine translated
# ("ở Hà Nội" -> "in" + "Hanoi"). Left out: words that change the meaning of what follows, and
# subjects, which the translator needs to build a clause ("tôi buồn ngủ" -> "I'm sleepy").
_PEEL = {p for p in PHRASES if p not in {
    "có thể", "không", "đi", "phải", "của", "được", "có rất nhiều", "từ", "về", "nên", "cho", "này",
    "rất", "vào", "nó", "em", "mình", "những", "các", "công việc", "vẫn", "tôi có", "mình có",
    "tôi không", "mình không", "tôi đang", "mình đang", "tôi là", "mình là", "tôi rất", "bạn có",
    "tôi thích", "mình thích", "tôi đã", "nếu", "tôi", "bạn", "chúng tôi", "chúng ta", "chúng mình",
    "cô ấy", "chị ấy", "bà ấy", "anh ấy", "ông ấy", "họ", "chúng nó"}}
# "umbrella của tôi" -> "my umbrella"
_POSSESSIVE = {"tôi": "my", "mình": "my", "em": "my", "bạn": "your", "anh ấy": "his", "cô ấy": "her",
               "chúng tôi": "our", "chúng ta": "our", "họ": "their"}
_OWNED = re.compile(rf"^của ({'|'.join(sorted(_POSSESSIVE, key=len, reverse=True))})(?!\w)", re.I)

# "Bạn có thể ... không?" is a question; its fragments do not show that on their own.
QUESTIONS = {"bạn có thể": "can you", "tôi có thể": "can I", "mình có thể": "can I",
             "bạn có": "do you", "bạn có thích": "do you like", "bạn có muốn": "do you want to"}
_QUESTION = re.compile(r"^(?:bạn|tôi|mình) có\b.*(\s+không)\s*\?*$", re.I)
_MAX_PHRASE = max(len(p.split()) for p in PHRASES)


def from_phrases(segment: str, extra: Mapping[str, str] = {}) -> Optional[str]:
    """Greedy longest match; None unless every word of the segment is covered."""
    words = segment.lower().split()
    out, i = [], 0
    while i < len(words):
        for n in range(min(_MAX_PHRASE, len(words) - i), 0, -1):
            phrase = " ".join(words[i:i + n])
            hit = extra.get(phrase) or PHRASES.get(phrase)
            if hit:
                out.append(hit)
                i += n
                break
        else:
            return None
    return " ".join(out)


def whole_draft(lid: LIDResult, translations: Sequence[str],
                names: Sequence[str] = ()) -> Optional[Tuple[str, List[Tuple[int, int]]]]:
    """The first whole-sentence translation that keeps the learner's meaning, with the learner's
    own word forms put back; None when there is none."""
    for text in translations:
        text = text.strip()
        if all(n in words(text.replace("'s", "")) for n in names) \
                and faithful(lid.normalized, lid.isolated_en, text):
            return restore(lid.isolated_en, text)
    return None


# The translator was also trained on software menus; short or lower-case input brings them back.
_MENU_TEXT = re.compile(r"_Other Organi[sz]er|@\w+|%\w|\w@\w|Synchroni[sz]ing folder", re.I)


def as_sentence(text: str) -> str:
    """Capital and full stop. "cuộc đua championship giờ mới start" as typed becomes "Synchronising
    folder failed"; written as a sentence it becomes "The championship race is now start."."""
    text = text.strip()
    text = text[:1].upper() + text[1:]
    return text if text[-1:] in ".!?…" else text + "."


_VERY = re.compile(r"(?<!\w)(?:rất|quá|lắm)(?!\w)", re.I)
_VERY_EN = {"very", "really", "so", "too", "lot", "much", "many", "such"}
_BASE_VERBS = "|".join(sorted({*_PAST, *"like prefer want need love hate agree believe".split()} - {"be"}))
_BE_VERB = re.compile(rf"(?:\b(?:am|is|are|was|were)|['’](?:m|s|re)) (?:(?:not|now|just|only|still|also) )*"
                      rf"(?:{_BASE_VERBS})\b", re.I)


def complete_first(lid: LIDResult, translations: Sequence[str], pieces: Sequence[str]) -> List[str]:
    """Best translations first; the translator's own order decides between equals.

    1. Without "be" + the learner's plain verb ("I'm not understand", "He's now wake up"): that
       error would be ours, and the corrector does not always repair it.
    2. With the Vietnamese content words: "The championship is now starting" has lost "cuộc đua"
       (race), "He drives fast" has lost "rất" (very). A word counts when the translation of its
       fragment and at least two translations of the whole sentence have it."""
    sets = [{w.lower() for w in words(t)} for t in translations]
    wanted = {w for p in pieces for w in content_words(p) if sum(w in s for s in sets) > 1}
    very = bool(_VERY.search(lid.normalized))

    def rank(k):
        broken = bool(_BE_VERB.search(restore(lid.isolated_en, translations[k])[0]))
        return broken, -len(wanted & sets[k]) - (very and bool(_VERY_EN & sets[k]))
    return [translations[k] for k in sorted(range(len(translations)), key=rank)]


def pick_supported(candidates: Sequence[str], translations: Sequence[str],
                   names: Sequence[str] = ()) -> str:
    """The fragment translation best supported by the translations of the whole sentence.
    A fragment alone is easily misread: "bác sĩ" -> "I'm sorry, doctor"."""
    known = {w.lower() for t in translations for w in words(t)}
    options = [p.strip(" .-") for c in candidates for p in (c, *c.split(","))]
    # "for Peter, and then ..." must not be cut down to the part without the name.
    options = [o for o in options if all(n in words(o.replace("'s", "")) for n in names)]
    options = [o for o in options if words(o) and not _MENU_TEXT.search(o)] or [candidates[0]]

    def support(o):
        ws = [w.lower() for w in words(o)]
        return sum(w in known for w in ws) / len(ws)
    return max(options, key=support)                    # the earliest one on a tie


def split_tail(core: str, following: str, after: str, opens: bool) -> Tuple[str, str, bool]:
    """("mua cái", "laptop") -> ("mua", "the", False): the end of a Vietnamese segment that belongs
    to the English word ``following``. ``after``: the Vietnamese behind that English run; the
    last value is True when its "này" / "đó" has been used up ("cái X này" -> "this X")."""
    segment = core.split()
    last = segment[-1].lower()
    if not following:
        return core, "", False
    if last in _LINKS and len(segment) > 1 and core.lower() not in PHRASES:
        return " ".join(segment[:-1]), _LINKS[last], False
    if last not in _CLASSIFIERS or following.lower() in _NOT_NOUN \
            or last == "con" and opens and len(segment) == 1:       # "Con goes ...": the child
        return core, "", False
    rest = segment[:-1]
    before = rest[-1].lower() if rest else ""
    pointed = _POINTED.match(after)
    this = _DEMONSTRATIVE[pointed[1].lower()] if pointed else ""
    if before in {"những", "các", "mấy"}:
        return " ".join(rest[:-1]), {"this": "these", "that": "those"}.get(this, "the"), bool(this)
    if before in _MANY:                                 # "hai cái laptop" -> "two laptop"
        return " ".join(rest), "", bool(this)
    if before == "một":
        return " ".join(rest[:-1]), "a", False
    if _OWNED.match(after.strip()):                     # "cái laptop của tôi" -> "my laptop"
        return " ".join(rest), "", False
    return " ".join(rest), this or "the", bool(this)


def _translate_segment(core: str, translate, extra: Mapping[str, str]) -> str:
    """Phrase table for the whole segment, else for function words at its start, with the
    translator for what remains."""
    whole = from_phrases(core, extra)
    if whole is not None:
        return whole
    words, head = core.split(), []
    while words:
        n = next((n for n in range(min(_MAX_PHRASE, len(words) - 1), 0, -1)
                  if " ".join(words[:n]).lower() in _PEEL), 0)
        if not n:
            break
        head.append(from_phrases(" ".join(words[:n]), extra))
        words = words[n:]
    rest = " ".join(words)
    new = from_phrases(rest, extra) or translate([rest])[0].strip().rstrip(".")
    if head and new[:1].isupper() and not words[0][0].isupper() and not re.match(r"I\b", new):
        new = new[0].lower() + new[1:]
    if head and head[-1] == "a":
        new = re.sub(r"^(?:a|an|the|it's an?) ", "", new, flags=re.I)
    return " ".join([*head, new])


def _between(lid: LIDResult) -> List[Tuple[int, int]]:
    """Char spans of the Vietnamese around the learner's English."""
    ends = [0, *(end for _, end in lid.en_runs)]
    return list(zip(ends, [*(start for start, _ in lid.en_runs), len(lid.normalized)]))


def _drop_bai(text: str, lid: LIDResult) -> str:
    starts = {start for start, end in lid.en_runs if words(text[start:end])
              and words(text[start:end])[0].lower() not in _NOT_NOUN}
    for m in reversed(list(re.finditer(r"(?<!\w)bài\s+", text, re.I))):
        if m.end() in starts:
            text = text[:m.start()] + text[m.end():]
    return text


def full_draft(lid: LIDResult, translate: Callable[[List[str]], List[str]],
               nbest: Optional[Callable[[str], List[str]]] = None,
               names: Sequence[str] = ()) -> Tuple[str, List[Tuple[int, int]]]:
    """The whole utterance in English, plus the char spans typed by the learner.

    "tooday, tôi ate bữa sáng" -> "tooday, I ate breakfast", spans of "tooday," and "ate".
    ``translate`` maps Vietnamese strings to English strings; ``nbest`` gives several
    translations of one string. With ``nbest`` the whole utterance is translated first, and
    piece by piece only when no translation keeps the learner's meaning."""
    text = lid.normalized
    if not any(t.lang == VI for t in lid.tokens):
        return text, [(0, len(text))]
    if not lid.en_runs:                                 # Vietnamese only
        options = nbest(text) if nbest and names else translate([text])
        kept = [o for o in options if all(n in o for n in names)]
        return (kept or options)[0].strip(), []

    if nbest is not None:
        # "bài essay": the translator reads bài as "song".
        typed = _drop_bai(text, lid)
        translations = []
        for version in dict.fromkeys([as_sentence(typed), typed]):
            found = [t for t in nbest(version) if not _MENU_TEXT.search(t)]
            translations += found
            segments = [s for s in (text[a:b].strip(" ,;:.!?…") for a, b in _between(lid)) if s]
            draft = whole_draft(lid, complete_first(lid, found, translate(segments)), names)
            if draft:
                return draft

        def translate(texts):
            out = []
            for t in texts:
                here = [n for n in names if n in words(t)]
                options = nbest(t)
                kept = [o for o in options if all(n in words(o.replace("'s", "")) for n in here)]
                if here and not kept:                   # better clumsy than without the name
                    kept = [f"{options[0].rstrip(' .')} {' and '.join(here)}"]
                out.append(pick_supported(kept or options, translations, here))
            return out

    question = _QUESTION.match(text)
    end_text = question.start(1) if question else len(text)          # without "không?"
    extra = QUESTIONS if question else {}
    out, spans, pos = "", [], 0
    runs = [*lid.en_runs, (end_text, end_text)]
    pointed = False                                     # "cái X này": "này" is translated already
    for k, (start, end) in enumerate(runs):
        piece = text[pos:start]
        if pointed:
            piece = " " + _POINTED.sub("", piece).lstrip()
            pointed = False
        owned = _OWNED.match(piece.strip())
        if owned and spans and spans[-1][1] == len(out.rstrip()):
            # The possessive goes in front of the learner's noun, the last word of the run.
            a, b = spans.pop()
            noun = a + out[a:b].rfind(" ") + 1
            mine = _POSSESSIVE[owned.group(1).lower()] + " "
            if noun > a:
                spans.append((a, noun - 1))
            out = out[:noun] + mine + out[noun:]
            spans.append((noun + len(mine), b + len(mine)))
            piece = " " + piece.strip()[owned.end():].lstrip() + (" " if piece[-1:].isspace() else "")
        core = piece.strip(" ,;:.!?…")
        if core:
            lead, tail = piece.split(core, 1)
            after = text[end:runs[k + 1][0]] if k + 1 < len(runs) else ""
            noun = "" if tail.strip() else (words(text[start:end]) or [""])[0]
            core, last, pointed = split_tail(core, noun, after, not out)
            new = _translate_segment(core, translate, extra) if core else ""
            new = " ".join(p for p in (new, last) if p)
            core = core or last
            if new[:1].isupper() and not re.match(r"I\b", new) and not core[0].isupper():
                new = new[0].lower() + new[1:]
            piece = lead + new + tail
        out = _join(out, re.sub(r" {2,}", " ", piece))
        if end > start:
            out = _join(out, " " if text[start - 1:start].isspace() else "")
            spans.append((len(out), len(out) + end - start))
            out += text[start:end]
        pos = end
    return out.rstrip() + ("?" if question else ""), spans


_SENTENCE_END = re.compile(r"(?<=[^\W\d_][.!?…])(?<!Mr\.)(?<!Mrs\.)(?<!Ms\.)(?<!Dr\.)(?<!\b\w\.)\s+(?=\w)")


def draft_by_sentence(text: str, lid, translate, nbest=None, names: Sequence[str] = ()):
    """``full_draft`` sentence by sentence: of a longer message the translator only renders the
    beginning. ``lid``: function text -> LIDResult."""
    out, spans = "", []
    for part in _SENTENCE_END.split(text):
        if not part.strip():
            continue
        draft, own = full_draft(lid(part), translate, nbest,
                                tuple(n for n in names if n in words(part.replace("'s", ""))))
        if out and draft:
            out += " " if out[-1] in ".!?…" else ". "
        spans += [(a + len(out), b + len(out)) for a, b in own]
        out += draft
    return out, spans


def _join(left: str, right: str) -> str:
    """Concatenate without doubling the space, so that earlier offsets stay valid."""
    return left + (right.lstrip() if not left or left[-1].isspace() else right)
