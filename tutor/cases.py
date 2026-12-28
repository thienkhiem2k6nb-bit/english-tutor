"""Case checks on whole-sentence candidates (DIALOGUE_MODE=bilingual).

  case 1  spelling   a non-word one letter away from a common word   tooday -> today
  case 2  agreement  pronoun subject + finite verb                   I eats -> I eat
  case 4  form       do/does/did + not, or a modal, + verb        didn't finished -> didn't finish
  case 3  tense      time expression + the verb it belongs to        yesterday I eat -> ate

``find_issues`` lists the clear errors of a sentence and ``repaired`` fixes them. The
corrector repairs them before the beam search and lowers the score of every candidate
that still has an issue. The rules only speak up
when the error is clear: "today, I ate" and "today, I eat" are both fine, so the learner's
own form stays and ``usage_notes`` explains the difference.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Collection, List, Optional

from wordfreq import zipf_frequency

# ───────────────────────────── verb forms ──────────────────────────────────────
_IRREGULAR = """
be was|become became|begin began|break broke|bring brought|build built|buy bought|catch caught|
choose chose|come came|do did|draw drew|drink drank|drive drove|eat ate|fall fell|feel felt|
fight fought|find found|fly flew|forget forgot|get got|give gave|go went|grow grew|have had|
hear heard|hold held|keep kept|know knew|leave left|lend lent|lose lost|make made|mean meant|
meet met|pay paid|ride rode|ring rang|rise rose|run ran|say said|see saw|sell sold|send sent|
sing sang|sit sat|sleep slept|speak spoke|spend spent|stand stood|steal stole|swim swam|
take took|teach taught|tell told|think thought|throw threw|understand understood|wake woke|
wear wore|win won|write wrote"""
_PAST = dict(pair.split() for pair in _IRREGULAR.replace("\n", "").split("|"))
_BASE = {past: base for base, past in _PAST.items()} | {"were": "be"}
_SAME = {"put", "cut", "read", "let", "set", "hit", "cost", "hurt", "shut", "quit", "bet"}
_VOWELS = "aeiou"


def past_form(base: str) -> str:
    if base in _PAST:
        return _PAST[base]
    if base.endswith("e"):
        return base + "d"
    if base.endswith("y") and base[-2:-1] not in _VOWELS:
        return base[:-1] + "ied"
    # stop -> stopped: one syllable, consonant + vowel + consonant
    if re.fullmatch(r"[^aeiou]+[aeiou][^aeiouwxy]", base):
        return base + base[-1] + "ed"
    return base + "ed"


def third_person(base: str) -> str:
    if base in ("have", "be"):
        return {"have": "has", "be": "is"}[base]
    if base.endswith("y") and base[-2:-1] not in _VOWELS:
        return base[:-1] + "ies"
    return base + ("es" if base.endswith(("s", "sh", "ch", "x", "z", "o")) else "s")


# ───────────────────────────── case 1: spelling ────────────────────────────────
@lru_cache(maxsize=4096)
def spelling_fix(word: str) -> Optional[str]:
    """The common word one letter away from a non-word, else None. Left alone: capitalised
    words (names), words of ERRANT's British word list or their American spelling, words that are frequent anyway
    (facebook) and Vietnamese typed without marks (banh)."""
    from errant.en.classifier import spell
    if len(word) < 4 or not (word.isascii() and word.isalpha() and word.islower()):
        return None
    freq = zipf_frequency(word, "en")
    british = {word.replace("or", "our"), word.replace("iz", "is"), word.replace("yz", "ys")}
    if spell & (british | {word}) or freq >= 3.2 or zipf_frequency(word, "vi") > freq:
        return None
    for stem in (word[:-2], word[:-1]):                 # goed, buyed, writed
        if word.endswith("ed") and stem in _PAST:
            return _PAST[stem]
    letters = "abcdefghijklmnopqrstuvwxyz"
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    near = {a + b[1:] for a, b in splits if b}
    near |= {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
    near |= {a + c + b[1:] for a, b in splits if b for c in letters}
    near |= {a + c + b for a, b in splits for c in letters}
    best = max(near - {word}, key=lambda w: (zipf_frequency(w, "en"), w))
    top = zipf_frequency(best, "en")
    return best if top >= 4.0 and top - freq >= 1.5 else None


# ────────────────────────────── time expressions ───────────────────────────────
_UNIT = (r"(?:night|week|weekend|month|year|summer|winter|spring|monday|tuesday|wednesday|thursday|"
         r"friday|saturday|sunday)")
_TIMES = [
    ("past", re.compile(rf"\b(?:yesterday(?!['’]s)|last {_UNIT}(?!['’]s)|ago)\b", re.I)),
    ("future", re.compile(rf"\b(?:tomorrow(?!['’]s)|next {_UNIT}(?!['’]s))\b", re.I)),
    ("habit", re.compile(rf"\b(?:every (?:day|morning|afternoon|evening|{_UNIT})|usually|always|often)\b",
                         re.I)),
    ("today", re.compile(r"\b(?:today(?!['’]s)|this (?:morning|afternoon|evening|week))\b", re.I)),
]
# "If I went tomorrow", "I wish he came tomorrow": the past form is not a past time.
_UNREAL = re.compile(r"\b(?:if|wish|would|could|rather)\b", re.I)


@dataclass
class Issue:
    case: str                  # "spelling" | "agreement" | "tense" | "form"
    index: int                 # token index
    fix: Optional[str] = None  # None: wrong, but there is no safe one-word repair
    cue: str = ""              # the time expression


def _finite(verb):
    """(token carrying the tense, "past" | "present" | "modal" | None)."""
    aux = [c for c in verb.children if c.dep_ in ("aux", "auxpass") and c.i < verb.i]
    if any(c.tag_ == "TO" for c in aux):
        return verb, None
    tok = aux[0] if aux else verb
    low = tok.lower_
    if tok.tag_ == "MD":
        return tok, "modal"
    if low in _SAME:
        return tok, None
    if low in _BASE or tok.tag_ == "VBD":
        return tok, "past"
    if tok.tag_ in ("VBP", "VBZ") or (tok.tag_ == "VB" and _subject(verb) is not None):
        return tok, "present"
    return tok, None


def _subject(verb):
    return next((c for c in verb.children if c.dep_ in ("nsubj", "nsubjpass")), None)


def _verb_of(token):
    """The verb a time expression belongs to; infinitives pass it on to their head."""
    while True:
        if token.pos_ in ("VERB", "AUX") and _finite(token)[1]:
            return token
        if token.head.i == token.i:
            break
        token = token.head
    return next((t for t in token.sent if t.pos_ in ("VERB", "AUX") and t.dep_ in ("ROOT", "ccomp")
                 and _finite(t)[1]), None)


def _timed_verbs(doc, vi_past: bool):
    """[(time, cue, verb)]. ``vi_past``: the learner said "đã" in Vietnamese."""
    out = []
    for time, pattern in _TIMES:
        for m in pattern.finditer(doc.text):
            tok = next((t for t in doc if t.idx + len(t) >= m.end()), None)
            verb = _verb_of(tok) if tok is not None else None
            if verb is not None:
                out.append((time, m.group(0), verb))
    if vi_past and not out:
        verb = next((t for t in doc if t.pos_ in ("VERB", "AUX") and _finite(t)[1]
                     and t.dep_ == "ROOT"), None)
        if verb is not None:
            out.append(("past", "đã", verb))
    return out


def _agreement(verb) -> Optional[Issue]:
    subj = _subject(verb)
    tok, tense = _finite(verb)
    if subj is None or tense not in ("present", "past") or any(c.dep_ == "conj" for c in subj.children):
        return None
    who, form = subj.lower_, tok.lower_
    if who not in ("i", "you", "we", "they", "he", "she", "it"):
        return None
    single = who in ("he", "she", "it")
    if tok.lemma_ == "be":
        good = {"present": "am" if who == "i" else "is" if single else "are",
                "past": "was" if single or who == "i" else "were"}[tense]
        # "I were" may be a wish; clitics ("'s", "'re") cannot be swapped word for word
        if form in ("am", "is", "are", "was") and form != good:
            return Issue("agreement", tok.i, good)
        return None
    if tense != "present":
        return None
    if single and tok.tag_ == "VBP" and form == tok.lemma_:
        # "She open her eyes and saw ...": the learner may mean "opened"; leave it to CoEdIT.
        story = tok.i == verb.i and any(t.tag_ == "VBD" for t in verb.sent)
        return Issue("agreement", tok.i, None if story else third_person(form))
    if not single and tok.tag_ == "VBZ" and form == third_person(tok.lemma_):
        return Issue("agreement", tok.i, tok.lemma_)
    return None


def _tense(time: str, cue: str, verb) -> Optional[Issue]:
    tok, tense = _finite(verb)
    lemma = _BASE.get(tok.lower_, tok.lemma_.lower())
    if time == "past" and tense == "present":
        if lemma == "have" and tok.i != verb.i:            # "yesterday I have eaten"
            return Issue("tense", tok.i, None, cue)
        fix = past_form(lemma)
        subj = _subject(verb)
        if fix == "was" and subj is not None and (
                subj.lower_ in ("you", "we", "they") or subj.tag_ in ("NNS", "NNPS")):
            fix = "were"
        return Issue("tense", tok.i, fix if tok.text[0] not in "'’" else None, cue)
    if time == "future" and tense == "past" and tok.i == verb.i and lemma != "be":
        return Issue("tense", tok.i, f"will {lemma}", cue)
    return None


# Never a participle: "can went" is a wrong form, but "will not achieved" may lack "be".
_ONLY_PAST = set("went came ate saw took gave wrote drove spoke knew began forgot broke chose drank "
                 "sang swam flew grew wore".split())


def base_form(word: str) -> Optional[str]:
    """finished -> finish, went -> go, goes -> go; None when ``word`` is no inflected verb."""
    if word in _SAME:
        return None
    if word in _BASE:
        return _BASE[word]
    stems = {word[:-1], word[:-2], word[:-3], word[:-3] + "y"}
    good = [s for s in stems - {"us"} if len(s) > 1 and word in (past_form(s), third_person(s))
            and zipf_frequency(s, "en") >= 3]
    return max(good, key=lambda s: zipf_frequency(s, "en"), default=None)


def _form(doc) -> List[Issue]:
    """The verb right after "didn't" or "can" must be the base form. CoEdIT misses this in
    longer sentences. After a modal only sure cases count. "did" counts only with "not": "what he did surprised me" is fine."""
    out = []
    for t in doc:
        do = t.lower_ in ("do", "does", "did")
        if not (do or t.tag_ == "MD"):
            continue
        i, negated = t.i + 1, False
        while i < len(doc) and (doc[i].lower_ in ("not", "n't", "n’t") or negated and doc[i].tag_ == "RB"):
            negated = True
            i += 1
        if i == len(doc) or do and not negated:
            continue
        verb = doc[i]
        if do and verb.tag_ not in ("VBD", "VBN", "VBZ") and verb.lower_ not in _BASE:
            continue
        if not do and verb.tag_ != "VBZ" and verb.lower_ not in _ONLY_PAST:
            continue
        base = base_form(verb.lower_)
        if base and base != verb.lower_:
            out.append(Issue("form", verb.i, base))
    return out


_WILL = re.compile(r"\b(?:will|shall|won['’]t)\b|['’]ll\b", re.I)
# Anything that can call for "will": a future time, a condition, a prediction or a promise.
_FUTURE_CUE = re.compile(
    r"\b(?:tomorrow|tonight|next|later|soon|future|coming|upcoming|if|unless|when|until|till|once|before|"
    r"after|in (?:a|an|\d+|two|three|few)|hope|think|believe|sure|promise|expect|maybe|probably|perhaps|"
    r"would|could|might|may|going to|gonna|20[2-9]\d)\b", re.I)


def adds_future(original: str, correction: str) -> bool:
    """The correction speaks of the future and the learner did not. CoEdIT likes to turn
    "We discuss the project" into "We will discuss the project"."""
    return bool(_WILL.search(correction)) and not _WILL.search(original) \
        and not _FUTURE_CUE.search(original)


def find_issues(doc, misspelled: Collection[str] = (), vi_past: bool = False) -> List[Issue]:
    """Clear errors of one sentence (a spaCy doc). ``misspelled``: the learner's
    non-words in lower case."""
    found = {}
    for t in doc:
        if t.lower_ in misspelled:
            found[t.i] = Issue("spelling", t.i, spelling_fix(t.lower_))
    for issue in _form(doc):
        found.setdefault(issue.index, issue)
    if not _UNREAL.search(doc.text):
        for time, cue, verb in _timed_verbs(doc, vi_past):
            issue = _tense(time, cue, verb)
            if issue:
                found.setdefault(issue.index, issue)
    for t in doc:
        if t.pos_ in ("VERB", "AUX"):
            issue = _agreement(t)
            if issue:
                found.setdefault(issue.index, issue)
    return [found[i] for i in sorted(found)]


def repaired(parse, text: str, misspelled: Collection[str] = (), vi_past: bool = False) -> str:
    """``text`` with every fixable issue fixed. Spelling goes first: the tagger and the time
    expressions need real words ("tooday")."""
    for only_spelling in (True, False):
        doc = parse(text)
        for issue in reversed(find_issues(doc, misspelled, vi_past)):
            if issue.fix and (issue.case == "spelling" or not only_spelling):
                t = doc[issue.index]
                fix = issue.fix[0].upper() + issue.fix[1:] if t.text[0].isupper() else issue.fix
                text = text[:t.idx] + fix + text[t.idx + len(t):]
    return text


# ───────────────────────────── both forms are fine ─────────────────────────────
def usage_notes(doc) -> List[str]:
    """Short Vietnamese notes where more than one tense is correct."""
    notes = []
    for time, cue, verb in _timed_verbs(doc, False):
        tok, tense = _finite(verb)
        subj = _subject(verb)
        lemma = _BASE.get(tok.lower_, tok.lemma_.lower())
        if tok.i != verb.i or lemma == "be" or subj is None:
            continue
        who, cue = subj.text, cue.lower()
        single = subj.lower_ in ("he", "she", "it") or subj.tag_ in ("NN", "NNP")
        now, past = third_person(lemma) if single else lemma, past_form(lemma)
        if time == "today" and tense in ("past", "present"):
            notes.append(f"Với '{cue}', cả hai cách đều đúng: '{who} {past}' khi việc đã xong, "
                         f"'{who} {now}' khi nói về thói quen hoặc lịch cố định.")
        elif time == "future" and tense == "present":
            notes.append(f"Với '{cue}', '{who} {now}' chỉ dùng cho lịch cố định; nói về dự định thì "
                         f"'{who} will {lemma}' tự nhiên hơn.")
        elif time == "habit" and tense == "past":
            notes.append(f"Với '{cue}', '{who} {past}' là thói quen trong quá khứ; nếu bây giờ vẫn "
                         f"làm thì dùng '{who} {now}'.")
    return list(dict.fromkeys(notes))


# ───────────────────────────── grounded replies ────────────────────────────────
# Nouns a follow-up question may use without inventing anything.
_GENERIC = set("""
kind type sort thing something anything everything time day today tomorrow yesterday week weekend
morning afternoon evening night month year way place part reason name lot bit favorite favourite
people person friend plan idea question one other people""".split())


def new_things(reply_doc, *known_docs) -> int:
    """How many nouns of the reply were never mentioned by the learner or the context."""
    known = _GENERIC | {t.lemma_.lower() for d in known_docs for t in d}
    return len({t.lemma_.lower() for t in reply_doc
                if t.pos_ in ("NOUN", "PROPN") and t.is_alpha} - known)


_ASKS = re.compile(r"\s*(?:do|does|did|is|are|was|were|have|has|had)\b", re.I)
_WHAT_DO = re.compile(r"\s*what (?:do|did|are|were|will|would) you (?:like to )?(?:do|doing)\b", re.I)
_NEGATED = re.compile(r"\b(?:not|never|no|cannot)\b|n['’]t\b", re.I)
_QUANTITY = {"a", "an", "one"}


def _content(doc) -> set:
    return {t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop
            and t.pos_ in ("NOUN", "PROPN", "VERB", "ADJ", "ADV")}


def asks_again(reply_doc, said_doc) -> bool:
    """The reply asks for what the learner has just said: "I went to school yesterday." -
    "What did you do yesterday?", "I have 3 books." - "How many books do you have?"."""
    reply, said = reply_doc.text.strip(), said_doc.text.strip()
    if not reply.endswith("?") or said.endswith("?") or _NEGATED.search(said):
        return False
    known = {t.lemma_.lower() for t in said_doc}
    many = re.match(r"\s*how many (\w+)", reply, re.I)
    if many:
        counted = {t.head.lemma_.lower() for t in said_doc
                   if t.dep_ == "nummod" or t.lower_ in _QUANTITY and t.dep_ == "det"}
        if many[1].lower() in ("do", "did", "are", "have"):         # "How many do you have?"
            return bool(counted)
        return any(t.lemma_.lower() in counted for t in reply_doc if t.lower_ == many[1].lower())
    if re.match(r"\s*how long\b", reply, re.I):
        return bool(re.search(r"\b(?:for|since)\b", said, re.I))
    content = _content(reply_doc)
    if _WHAT_DO.match(reply):                           # "... yesterday", "... if you were rich"
        content.discard("like")                         # "What would you like to do ...?"
        return bool(content) and content <= known
    return bool(_ASKS.match(reply)) and bool(content) and content <= known


# The tutor knows nobody the learner talks about: "Huong is a friend of mine".
_CLAIM = re.compile(r"\b(?:of mine|I(?:['’]ve| have) been|my (?:friend|mother|father|brother|sister|wife|husband|teacher))\b", re.I)
_TAG = re.compile(r"^(.*),\s*\w+n['’]t (\w+)\?\s*$")


def odd_reply(reply: str) -> bool:
    """An invented acquaintance, or a tag question about somebody else ("Huong is ..., aren't you?")."""
    tag = _TAG.match(reply)
    return bool(_CLAIM.search(reply)) or bool(
        tag and tag[2].lower() in ("i", "you", "we")
        and not re.search(rf"\b{tag[2]}\b", tag[1], re.I))
