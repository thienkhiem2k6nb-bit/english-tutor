"""
lid_module.py — Stage 1: word-level Language Identification (LID) for
Vietnamese–English code-switched learner utterances.

Pipeline role
-------------
    U = "Tôi muốn book một flight ticket to London"
        │  tokenize (contractions / hyphens / punctuation preserved)
        │  emission:  p(w_i ∈ EN)  from  heuristics  [+ fastText | MaskLID]
        │  context:   2-state HMM forward–backward (EN/VI) smoothing
        ▼
    U_EN = "book flight ticket to London"   →  CoEdIT GEC input  G = (P_GEC, U_EN)

Design (after the reference repositories)
-----------------------------------------
* cisnlp/masklid       – optional ``MaskLIDBackend`` (GlotLID, ``assign="switch"``,
                         ``return_words=True``); its Viterbi "switch penalty" idea is
                         mirrored here by the HMM transition probability.
* fasttext-langdetect  – optional ``FastTextBackend`` (``lid.176.ftz`` or GlotLID),
                         per-token p(EN) renormalised over {EN, VI}.
* microsoft/LID-tool   – dictionary lookup + word classifier + context smoothing.
* andrianllmm/tagLID   – rule layer for contractions, hyphenation, punctuation.
* sagorbrur/codeswitch – ``LIDBackend`` protocol: a Transformer token classifier can
                         be dropped in later by returning per-word p(EN).

The default (``backend=None``) is a dependency-free heuristic estimator built from
Vietnamese diacritics, Vietnamese syllable phonotactics and small EN/VI lexicons,
so the module runs offline on a 2-core CPU in well under a millisecond/utterance.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

__all__ = [
    "TokenLID",
    "LIDResult",
    "Token",
    "tokenize",
    "HeuristicScorer",
    "LIDBackend",
    "FastTextBackend",
    "MaskLIDBackend",
    "WordLevelLID",
    "evaluate_tags",
]

logger = logging.getLogger(__name__)

EN, VI, OTHER = "EN", "VI", "OTHER"


# ════════════════════════════════════════════════════════════════════════════
# Output data structures
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class TokenLID:
    """Per-token LID decision.

    ``p_en`` is the context-smoothed posterior p(w_i ∈ EN | U).  For OTHER tokens
    (punctuation, numbers, non-Latin script) it is 0.0 and carries no meaning.
    """

    token: str
    lang: str                 # "EN" | "VI" | "OTHER"
    p_en: float               # posterior after context smoothing
    p_en_raw: float = 0.0     # emission before smoothing (for inspection)
    source: str = ""          # evidence that produced the emission
    start: int = 0            # char offsets into the NFC-normalised utterance
    end: int = 0


@dataclass
class LIDResult:
    raw_utterance: str
    tokens: List[TokenLID] = field(default_factory=list)
    isolated_en: str = ""     # U_EN
    has_english: bool = False
    normalized: str = ""      # NFC-normalised utterance the offsets below refer to
    # U_EN is made of runs of neighbouring English tokens, joined where Vietnamese was cut.
    en_runs: List[Tuple[int, int]] = field(default_factory=list)  # char spans in `normalized`
    en_run_starts: List[int] = field(default_factory=list)        # start of each run in U_EN
    # Code-switch boundaries: char offsets in U_EN where Vietnamese words were removed.
    # A run that opens a sentence of the utterance is not a boundary.
    boundaries: List[int] = field(default_factory=list)

    @property
    def tags(self) -> List[str]:
        return [t.lang for t in self.tokens]

    @property
    def en_tokens(self) -> List[str]:
        return [t.token for t in self.tokens if t.lang == EN]

    def to_dict(self) -> dict:
        return asdict(self)

    def pretty(self) -> str:
        rows = [f"{t.token:<14} {t.lang:<6} p_en={t.p_en:.3f} "
                f"(raw={t.p_en_raw:.2f}, {t.source})" for t in self.tokens]
        return "\n".join(rows + [f"U_EN = {self.isolated_en!r}  has_english={self.has_english}"])


# ════════════════════════════════════════════════════════════════════════════
# Tokenisation
# ════════════════════════════════════════════════════════════════════════════
WORD, NUM, PUNCT = "WORD", "NUM", "PUNCT"

_L = r"[^\W\d_]"  # any Unicode letter
_TOKEN_RE = re.compile(
    rf"""
    (?P<word>{_L}+(?:['’]{_L}+)*(?:-{_L}+(?:['’]{_L}+)*)*)   # don't, I'm, well-known
  | (?P<num>\d+(?:[.,:/]\d+)*(?:%|{_L}+)?)                 # 2, 3.5, 12:30, 10%, 3pm
  | (?P<punct>[^\w\s])                                     # any other symbol
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class Token:
    text: str
    kind: str      # WORD | NUM | PUNCT
    start: int
    end: int


def normalize_text(text: str) -> str:
    """NFC-normalise (decomposed Vietnamese input → precomposed) and trim."""
    return unicodedata.normalize("NFC", text or "").strip()


def tokenize(text: str) -> List[Token]:
    """Split into words/numbers/punctuation keeping char offsets.

    Contractions (``don't``, ``I'm``, ``it’s``) and hyphenated compounds
    (``well-known``) stay single tokens so U_EN remains grammatical for CoEdIT.
    """
    out: List[Token] = []
    for m in _TOKEN_RE.finditer(text):
        kind = WORD if m.group("word") else NUM if m.group("num") else PUNCT
        out.append(Token(m.group(0), kind, m.start(), m.end()))
    return out


# ════════════════════════════════════════════════════════════════════════════
# Linguistic resources
# ════════════════════════════════════════════════════════════════════════════
# Vietnamese-specific letters (precomposed, lower-case; upper-case handled by .lower()).
_VI_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
)
# Letters that are strongly Vietnamese even if an English loanword might carry é/à.
_VI_STRONG_CHARS = set("ảãạăằắẳẵặâầấẩẫậẻẽẹêềếểễệỉĩịỏõọôồốổỗộơờớởỡợủũụưừứửữựỳỷỹỵđ")
_EN_LOANWORDS_WITH_ACCENTS = {"café", "cafés", "résumé", "resumé", "fiancé", "fiancée",
                              "cliché", "déjà", "à", "attaché", "protégé", "entrée"}

_EN_CLITICS = ("n't", "'s", "'m", "'re", "'ve", "'ll", "'d")

# Vietnamese orthographic syllable: (onset)(1–3 vowels)(coda).  Checked on the
# diacritic-stripped, lower-cased token.  A Vietnamese token is ONE syllable, so
# anything that fails (flight, book, London, ticket, tired …) is not Vietnamese.
_VI_SYLLABLE_RE = re.compile(
    r"^(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?"
    r"[aeiouy]{1,3}"
    r"(?:ch|ng|nh|[cmnpt])?$"
)
_NON_VI_LETTERS = set("fjwz")

# Common English words (function words + learner vocabulary).  Words that are
# also plausible unaccented Vietnamese end up in both sets → ambiguous.
EN_LEXICON = set("""
a about after again all also always am an and any are as ask at away back bad be
because been before best better big book both boy but buy by call came can car
cat come could cut day did do does dog done down each eat end even every far feel
few find fine first for from fun gave get girl give go going good got great had
has hat have he her here him his home hot how i if in into is it its job just
keep kind know last late left let like little live long look lot love made make
man many may me meet men met more most much must my name need never new next nice
no not now of off ok okay old on once one only open or other our out over own
pay people place play please put read real right run said same saw say see seen
she should show sit so some soon still stop study such sun take talk tell ten
than thank thanks that the their them then there these they thing think this
those time tired to today told too top try two up us use very want was way we
well went were what when where which while who why will with work would yes yet
you your hi hello bye book flight ticket hotel room trip travel meeting email
phone call class teacher student school homework test exam job office boss team
project deadline money price cheap expensive buy sell shop market food drink
coffee tea water movie music game party weekend morning night tonight tomorrow
yesterday week month year friend family mother father sister brother happy sad
busy free help sorry thanks easy hard fast slow late early learn improve speak
english vietnamese practice grammar word sentence
""".split())

# Frequent Vietnamese syllables written WITHOUT diacritics (learners often type
# like this).  Diacritic-bearing tokens never need a lexicon lookup.
VI_LEXICON = set("""
toi ban minh anh chi em no ho chung ta la co khong muon di an uong ngu lam hoc
choi mua cho cua voi va nhung ma thi rat qua nay kia do day ay gi sao nao dau bao
nhieu mot hai ba bon nam sau bay tam chin muoi tram nghin ngay thang gio phut hom
mai truoc trong ngoai tren duoi nha xe com pho nuoc ca phe tra sach viet noi nghe
doc thay biet hieu nghi can phai duoc bi se da dang vua moi cung deu con cai chiec
nguoi be me bo ong chu thich yeu ghet dep xau to nho lon cao thap nhanh cham vui
buon met khoe tot xin chao cam on vang u oi nhe nhi a ha thoi roi chua lai ra vao
len xuong ve den tu o tai vi nen neu khi luc de giup hay hoac hon nhat nhu theo
bang tieng lop truong cong ty viec tien gia re dat may chuyen du lich khach san
phong in it the toan
""".split())

# Prior p(EN) for frequent cross-lingual homographs (the hard cases). Context decides.
AMBIGUOUS_PRIORS: Dict[str, float] = {
    "to": 0.50,   # EN prep  | VI "to" (big)
    "a": 0.60,    # EN det   | VI interjection "à/a"
    "an": 0.50,   # EN det   | VI "an" (an toàn), "ăn" typed without marks
    "in": 0.55,   # EN prep  | VI "in" (print)
    "it": 0.60,   # EN pron  | VI "ít"
    "me": 0.45,   # EN pron  | VI "mẹ"
    "the": 0.70,  # EN det   | VI "thế/thể"
    "on": 0.50,   # EN prep  | VI "ổn/ơn"
    "do": 0.50,   # EN verb  | VI "do/đó"
    "no": 0.50,   # EN       | VI "nó"
    "can": 0.55,  # EN modal | VI "cần"
    "may": 0.50,  # EN modal | VI "máy/may"
    "be": 0.50,   # EN       | VI "bé"
    "cho": 0.25,  # not EN, but listed by learners as confusable (VI "cho")
    "hay": 0.30,  # EN rare  | VI "hay"
    "ban": 0.30,  # EN ban   | VI "bạn"
    "con": 0.30,  # EN con   | VI "con"
    "met": 0.45,  # EN met   | VI "mệt"
    "tam": 0.30,
}

# Emission constants (probabilities that w ∈ EN given one piece of evidence)
P_DIACRITIC = 0.02
P_CONTRACTION = 0.98
P_PRONOUN_I = 0.97
P_EN_ONLY_LEX = 0.90
P_VI_ONLY_LEX = 0.10
P_NOT_VI_SHAPED = 0.95
P_VI_SHAPED_UNKNOWN = 0.35


def strip_diacritics(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def has_vi_diacritic(word: str) -> bool:
    return any(c in _VI_CHARS for c in word.lower())


def is_vi_syllable_shaped(word: str) -> bool:
    """True if ``word`` could be a (diacritic-free) Vietnamese syllable."""
    w = strip_diacritics(word.lower())
    if any(c in _NON_VI_LETTERS for c in w):
        return False
    return bool(_VI_SYLLABLE_RE.match(w))


def _is_latin_word(word: str) -> bool:
    for c in word:
        if c.isalpha() and not unicodedata.name(c, "").startswith("LATIN"):
            return False
    return True


# ════════════════════════════════════════════════════════════════════════════
# Emission scorers
# ════════════════════════════════════════════════════════════════════════════
class HeuristicScorer:
    """Rule/lexicon/phonotactic estimator of p(w ∈ EN), no external weights."""

    def __init__(self,
                 en_lexicon: Optional[set] = None,
                 vi_lexicon: Optional[set] = None,
                 ambiguous_priors: Optional[Dict[str, float]] = None):
        self.en_lex = en_lexicon if en_lexicon is not None else EN_LEXICON
        self.vi_lex = vi_lexicon if vi_lexicon is not None else VI_LEXICON
        self.ambiguous = ambiguous_priors if ambiguous_priors is not None else AMBIGUOUS_PRIORS

    def score(self, word: str) -> Tuple[float, str]:
        """Return (p_en, evidence_source) for a single WORD token."""
        w = word.replace("’", "'")
        low = w.lower()

        # 1. English contractions: don't, I'm, it's, we'll …
        if "'" in low and low.endswith(_EN_CLITICS):
            return P_CONTRACTION, "contraction"

        # 2. Hyphenated compounds: average the parts (well-known, check-in)
        if "-" in low:
            parts = [p for p in low.split("-") if p]
            scores = [self.score(p)[0] for p in parts]
            return sum(scores) / len(scores), "hyphen"

        # 3. Vietnamese diacritics: near-certain VI
        if has_vi_diacritic(low):
            if low in _EN_LOANWORDS_WITH_ACCENTS and not any(c in _VI_STRONG_CHARS for c in low):
                return 0.80, "loanword"
            return P_DIACRITIC, "diacritic"

        # 4. Pronoun "I" (capital) is unambiguous
        if w == "I":
            return P_PRONOUN_I, "lexicon"

        # 5. Known homographs
        if low in self.ambiguous:
            return self.ambiguous[low], "ambiguous"

        in_en, in_vi = low in self.en_lex, low in self.vi_lex
        if in_en and in_vi:
            return 0.50, "ambiguous"
        if in_en:
            if not is_vi_syllable_shaped(low):  # two independent EN signals
                return P_NOT_VI_SHAPED, "lexicon+phonotactic"
            return P_EN_ONLY_LEX, "lexicon"
        if in_vi:
            return P_VI_ONLY_LEX, "lexicon"

        # 6. Phonotactics: impossible as a Vietnamese syllable → English
        if not is_vi_syllable_shaped(low):
            return P_NOT_VI_SHAPED, "phonotactic"
        return P_VI_SHAPED_UNKNOWN, "phonotactic"


class LIDBackend(Protocol):
    """Pluggable statistical backend (fastText, MaskLID, Transformer tagger …).

    ``score_words`` receives the WORD tokens of one utterance (plus the full
    text, for sentence-level models) and returns p(EN) per word, or ``None``
    where it has no opinion.
    """

    name: str

    def score_words(self, words: Sequence[str], text: str) -> List[Optional[float]]:
        ...


class FastTextBackend:
    """Per-token fastText LID (``lid.176.ftz`` ≈ 0.9 MB, or GlotLID ``model_v4.bin``).

    p(EN) = p(en) / (p(en) + p(vi)) over the model's top-k labels.
    Download: https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz
    Install : ``pip install fasttext-wheel`` (or ``fasttext-turbo``, NumPy-2 safe).
    """

    name = "fasttext"
    EN_LABELS = ("__label__en", "__label__eng_Latn")
    VI_LABELS = ("__label__vi", "__label__vie_Latn")

    def __init__(self, model_path: str, k: int = 20, min_mass: float = 1e-3):
        import fasttext  # optional dependency

        try:  # silence fastText's load_model deprecation warning
            fasttext.FastText.eprint = lambda *a, **kw: None
        except AttributeError:
            pass
        self.model = fasttext.load_model(model_path)
        self.k = k
        self.min_mass = min_mass

    def _predict(self, text: str) -> Dict[str, float]:
        text = text.replace("\n", " ")
        try:
            labels, probs = self.model.predict(text, k=self.k)
            return dict(zip(labels, map(float, probs)))
        except ValueError:  # fasttext 0.9.2 + NumPy 2 (`copy=False`) incompatibility
            return {lab: float(p) for p, lab in self.model.f.predict(text, self.k, 0.0, "strict")}

    def score_words(self, words: Sequence[str], text: str) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        for w in words:
            dist = self._predict(w.lower())
            p_en = sum(dist.get(l, 0.0) for l in self.EN_LABELS)
            p_vi = sum(dist.get(l, 0.0) for l in self.VI_LABELS)
            out.append(p_en / (p_en + p_vi) if p_en + p_vi >= self.min_mass else None)
        return out


class MaskLIDBackend:
    """Code-switch LID with cisnlp/MaskLID over GlotLID (zero retraining).

    Requires ``masklid.py`` on the path and a GlotLID model, e.g.
    ``wget https://huggingface.co/cis-lmu/glotlid/resolve/main/model_v4.bin``.
    MaskLID returns hard labels; they are mapped to ``confidence`` / ``1-confidence``.
    """

    name = "masklid"
    EN, VI = "__label__eng_Latn", "__label__vie_Latn"

    def __init__(self, model_path: str, confidence: float = 0.90, **predict_kwargs):
        from masklid import MaskLID  # optional dependency

        self.model = MaskLID(model_path, languages=[self.EN, self.VI], renormalize=True)
        self.confidence = confidence
        # Recommended setting from the MaskLID README: every word assigned by a
        # Viterbi pass with a switch penalty (short ambiguous words follow neighbours).
        self.kwargs = dict(beta=20, alpha=5, min_length=1, min_prob=0.3,
                           assign="switch", switch_penalty=4, min_chars=1)
        self.kwargs.update(predict_kwargs)

    def score_words(self, words: Sequence[str], text: str) -> List[Optional[float]]:
        _, ml_words, ml_labels = self.model.predict_codeswitch(text, return_words=True, **self.kwargs)
        # Align MaskLID's words (punctuation split off, label None) to our WORD tokens.
        labelled = [(w, l) for w, l in zip(ml_words, ml_labels) if l is not None]
        out: List[Optional[float]] = []
        j = 0
        for w in words:
            p: Optional[float] = None
            for jj in range(j, min(j + 3, len(labelled))):
                if labelled[jj][0].lower() == w.lower():
                    lab = labelled[jj][1]
                    p = self.confidence if lab == self.EN else 1 - self.confidence if lab == self.VI else None
                    j = jj + 1
                    break
            out.append(p)
        return out


# ════════════════════════════════════════════════════════════════════════════
# Context smoothing: 2-state HMM, forward–backward posteriors
# ════════════════════════════════════════════════════════════════════════════
def forward_backward(p_en: Sequence[float], switch_prob: float) -> List[float]:
    """Posterior p(EN) per position for a 2-state (EN, VI) HMM.

    Emissions are the scaled likelihoods (p_en, 1-p_en); ``switch_prob`` is the
    per-boundary language-switch probability (MaskLID's switch penalty, LID-tool's
    context window). A confident token keeps its label; an ambiguous one follows
    its neighbours.
    """
    n = len(p_en)
    if n == 0:
        return []
    eps = 1e-4
    em = [(min(max(p, eps), 1 - eps), 1 - min(max(p, eps), 1 - eps)) for p in p_en]
    stay = 1.0 - switch_prob
    T = ((stay, switch_prob), (switch_prob, stay))

    alpha = [(0.0, 0.0)] * n
    a = (0.5 * em[0][0], 0.5 * em[0][1])
    s = sum(a)
    alpha[0] = (a[0] / s, a[1] / s)
    for t in range(1, n):
        pa = alpha[t - 1]
        a = tuple(em[t][j] * (pa[0] * T[0][j] + pa[1] * T[1][j]) for j in (0, 1))
        s = sum(a)
        alpha[t] = (a[0] / s, a[1] / s)

    beta = [(1.0, 1.0)] * n
    for t in range(n - 2, -1, -1):
        nb = beta[t + 1]
        b = tuple(sum(T[i][j] * em[t + 1][j] * nb[j] for j in (0, 1)) for i in (0, 1))
        s = sum(b)
        beta[t] = (b[0] / s, b[1] / s)

    post = []
    for t in range(n):
        e, v = alpha[t][0] * beta[t][0], alpha[t][1] * beta[t][1]
        post.append(e / (e + v))
    return post


# ════════════════════════════════════════════════════════════════════════════
# Main estimator
# ════════════════════════════════════════════════════════════════════════════
_OPENERS = set("([{\"“‘'«")
_TRAILING_STRIP = ",;:-–—/([{\"“‘«"
_LEADING_STRIP = ",;:.!?-–—/)]}\"”’»"
_SENTENCE_END = (".", "!", "?", "…")
_HARD_SOURCES = {"diacritic", "contraction"}


class WordLevelLID:
    """Hybrid word-level LID: heuristics [+ backend] → HMM smoothing → U_EN.

    Args:
        backend: optional ``LIDBackend`` (``FastTextBackend``, ``MaskLIDBackend``…).
        backend_weight: weight of the backend in the emission blend for tokens
            longer than 3 characters (short tokens use half this weight because
            character-n-gram models are unreliable on them).
        switch_prob: HMM probability of switching language between adjacent words.
        threshold: posterior p(EN) at or above which a word is tagged EN.
    """

    def __init__(self,
                 backend: Optional[LIDBackend] = None,
                 backend_weight: float = 0.5,
                 switch_prob: float = 0.3,
                 threshold: float = 0.5,
                 scorer: Optional[HeuristicScorer] = None):
        if not 0.0 < switch_prob < 0.5:
            raise ValueError("switch_prob must be in (0, 0.5)")
        self.backend = backend
        self.backend_weight = backend_weight
        self.switch_prob = switch_prob
        self.threshold = threshold
        self.scorer = scorer or HeuristicScorer()

    # ---------------------------------------------------------------- factory
    @classmethod
    def from_config(cls, backend: str = "heuristic", model_path: Optional[str] = None,
                    **kwargs) -> "WordLevelLID":
        """Build with ``backend`` ∈ {heuristic, fasttext, masklid}; falls back to
        heuristic (with a warning) if the optional dependency/model is missing."""
        be: Optional[LIDBackend] = None
        if backend != "heuristic":
            try:
                if not model_path:
                    raise ValueError(f"model_path is required for backend={backend!r}")
                be = {"fasttext": FastTextBackend, "masklid": MaskLIDBackend}[backend](model_path)
            except Exception as exc:  # ImportError, missing file, bad name …
                logger.warning("LID backend %r unavailable (%s); using heuristic fallback.",
                               backend, exc)
        return cls(backend=be, **kwargs)

    # ------------------------------------------------------------- emissions
    def _emissions(self, words: List[str], text: str) -> List[Tuple[float, str]]:
        em = [self.scorer.score(w) for w in words]
        if self.backend is None or not words:
            return em
        try:
            bp = self.backend.score_words(words, text)
        except Exception as exc:
            logger.warning("Backend %s failed (%s); heuristic only.", self.backend.name, exc)
            return em
        blended = []
        for w, (ph, src), pb in zip(words, em, bp):
            if pb is None or src in _HARD_SOURCES:
                blended.append((ph, src))
                continue
            wt = self.backend_weight if len(w) > 3 else self.backend_weight / 2
            blended.append(((1 - wt) * ph + wt * pb, f"{src}+{self.backend.name}"))
        return blended

    # ------------------------------------------------------------------ public
    def identify(self, utterance: str) -> LIDResult:
        text = normalize_text(utterance)
        toks = tokenize(text)

        # Word tokens in Latin script go through the HMM; everything else is OTHER.
        lid_idx = [i for i, t in enumerate(toks) if t.kind == WORD and _is_latin_word(t.text)]
        words = [toks[i].text for i in lid_idx]
        emissions = self._emissions(words, text)
        posts = forward_backward([p for p, _ in emissions], self.switch_prob)

        out: List[TokenLID] = [
            TokenLID(t.text, OTHER, 0.0, 0.0, t.kind.lower(), t.start, t.end) for t in toks
        ]
        for i, (p_raw, src), post in zip(lid_idx, emissions, posts):
            out[i].lang = EN if post >= self.threshold else VI
            out[i].p_en = round(post, 4)
            out[i].p_en_raw = round(p_raw, 4)
            out[i].source = src

        isolated, runs, run_starts, boundaries = self._isolate_english(out, text)
        return LIDResult(raw_utterance=utterance, tokens=out, isolated_en=isolated,
                         has_english=any(t.lang == EN for t in out), normalized=text,
                         en_runs=runs, en_run_starts=run_starts, boundaries=boundaries)

    __call__ = identify

    def identify_batch(self, utterances: Sequence[str]) -> List[LIDResult]:
        return [self.identify(u) for u in utterances]

    # ------------------------------------------------------- U_EN extraction
    @staticmethod
    def _keep_flags(toks: List[TokenLID]) -> List[bool]:
        """Which tokens belong to U_EN: EN words plus numbers/punctuation that
        attach to EN words."""
        n = len(toks)

        def neighbour_word(i: int, step: int) -> Optional[TokenLID]:
            j = i + step
            while 0 <= j < n:
                if toks[j].source not in ("punct", "num"):
                    return toks[j]
                j += step
            return None

        keep = [False] * n
        for i, t in enumerate(toks):
            if t.lang == EN:
                keep[i] = True
            elif t.source in ("num", "punct"):
                prev_w, next_w = neighbour_word(i, -1), neighbour_word(i, +1)
                prev_en = prev_w is not None and prev_w.lang == EN
                next_en = next_w is not None and next_w.lang == EN
                if t.source == "num":
                    keep[i] = prev_en or next_en
                elif t.token in _OPENERS:
                    keep[i] = next_en
                else:
                    keep[i] = prev_en
        return keep

    @classmethod
    def _isolate_english(cls, toks: List[TokenLID], text: str):
        """Build U_EN from the kept tokens and remember where Vietnamese was cut out.

        Original spacing is kept between originally adjacent kept tokens
        ("it," / "I'm"); a single space joins spans separated by removed words.

        Returns (U_EN, runs, run_starts, boundaries), see ``LIDResult``.
        """
        kept = [i for i, k in enumerate(cls._keep_flags(toks)) if k]
        while kept and toks[kept[0]].token in _LEADING_STRIP:
            kept.pop(0)
        while kept and toks[kept[-1]].token in _TRAILING_STRIP:
            kept.pop()

        def word_removed(lo: int, hi: int) -> bool:
            return any(t.source not in ("punct", "num") for t in toks[lo:hi])

        out = ""
        runs: List[Tuple[int, int]] = []
        run_starts: List[int] = []
        boundaries: List[int] = []
        prev = -1
        for i in kept:
            t = toks[i]
            if out and not (prev == i - 1 and toks[prev].end == t.start):
                out += " "
            if runs and prev == i - 1:
                runs[-1] = (runs[-1][0], t.end)
            else:
                runs.append((t.start, t.end))
                run_starts.append(len(out))
                opens_sentence = text[:t.start].rstrip()[-1:] in _SENTENCE_END
                if word_removed(prev + 1, i) and not opens_sentence:
                    boundaries.append(len(out))
            out += t.token
            prev = i
        if kept and word_removed(prev + 1, len(toks)):
            boundaries.append(len(out))
        return out, runs, run_starts, boundaries


# ════════════════════════════════════════════════════════════════════════════
# Evaluation helper
# ════════════════════════════════════════════════════════════════════════════
def evaluate_tags(results: Sequence[LIDResult], gold: Sequence[Sequence[str]]) -> Dict[str, float]:
    """Token accuracy + EN precision/recall/F1 over WORD tokens.

    ``gold[k]`` lists EN/VI tags for the WORD tokens of ``results[k]`` (OTHER tokens
    are skipped, so gold only needs one tag per word).
    """
    tp = fp = fn = correct = total = 0
    for res, g in zip(results, gold):
        pred = [t.lang for t in res.tokens if t.lang != OTHER]
        if len(pred) != len(g):
            raise ValueError(f"length mismatch for {res.raw_utterance!r}: {pred} vs {list(g)}")
        for p, y in zip(pred, g):
            total += 1
            correct += p == y
            tp += p == EN and y == EN
            fp += p == EN and y != EN
            fn += p != EN and y == EN
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": correct / total if total else 0.0,
            "en_precision": prec, "en_recall": rec, "en_f1": f1, "n_tokens": total}


# ════════════════════════════════════════════════════════════════════════════
# Demo / CLI
# ════════════════════════════════════════════════════════════════════════════
_DEMO = [
    "Tôi muốn book một flight ticket to London",
    "Cái nhà này to quá",
    "Tôi không like it, I'm tired",
    "I want an apple, nhưng mà đắt quá",
    "Tôi cần in tài liệu này trước khi đi meeting",
    "I live in Hanoi and I don't like the traffic.",
    "Hôm nay trời đẹp quá!",
    "toi muon book mot flight den Paris",
    "Đây là một well-known brand, chị ơi",
]


def _main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import json
    import sys

    ap = argparse.ArgumentParser(description="Stage-1 word-level VI/EN LID")
    ap.add_argument("text", nargs="*", help="utterance(s); demo sentences if omitted")
    ap.add_argument("--backend", default="heuristic", choices=["heuristic", "fasttext", "masklid"])
    ap.add_argument("--model", help="path to lid.176.ftz / GlotLID model_v4.bin")
    ap.add_argument("--json", action="store_true", help="print LIDResult as JSON")
    ap.add_argument("--test", action="store_true", help="run the unit tests")
    args = ap.parse_args(argv)

    if args.test:
        import os
        import unittest
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        suite = unittest.defaultTestLoader.discover(os.path.join(root, "tests"), pattern="test_lid_module.py",
                                                    top_level_dir=os.path.join(root, "tests"))
        ok = unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
        return 0 if ok else 1

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    lid = WordLevelLID.from_config(args.backend, args.model)
    for u in (args.text or _DEMO):
        res = lid(u)
        if args.json:
            json.dump(res.to_dict(), sys.stdout, ensure_ascii=False)
            print()
        else:
            print(f"\nU    = {u!r}")
            print(res.pretty())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
