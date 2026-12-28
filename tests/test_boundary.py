"""Where Vietnamese was cut out of U, the corrector must not add articles or capitals.

Real LID and ERRANT; only the CoEdIT beams are given, so no model download is needed.
"""

import threading
from types import SimpleNamespace

import errant
import pytest

from tutor.pipeline import Config, Corrector, build_lid, compose_full_sentence

LID = build_lid()
PAPER = "Tôi muốn book một flight ticket to London"


@pytest.fixture(scope="module")
def annotator():
    return errant.load("en")


@pytest.fixture
def run(annotator):
    def _run(utterance, *beams, boundaries=True):
        c = Corrector.__new__(Corrector)               # skip loading CoEdIT
        c.cfg, c.annotator = Config(), annotator
        c.lm = SimpleNamespace(lock=threading.Lock())
        c.candidates = lambda text: [(b, -0.1 * (i + 1)) for i, b in enumerate(beams)]
        lid = LID(utterance)
        gec = c.correct(lid.isolated_en, lid.en_run_starts, lid.boundaries if boundaries else ())
        full = compose_full_sentence(lid.normalized, lid.en_runs, gec["runs_corrected"])
        return gec["corrected"], full, [(e["original"], e["correction"]) for e in gec["edits"]]
    return _run


@pytest.mark.parametrize("utterance,u_en,at", [
    (PAPER, "book flight ticket to London", ["book", "flight"]),
    ("I like it, nhưng mà đắt quá", "I like it", [""]),           # cut after the English part
    ("she go to school", "she go to school", []),                 # nothing was cut
    ("Tôi mệt quá. she go home", "she go home", []),              # opens its own sentence
])
def test_boundary_positions(utterance, u_en, at):
    res = LID(utterance)
    assert res.isolated_en == u_en
    assert [u_en[b:].split(" ")[0] for b in res.boundaries] == at


def test_paper_example_has_no_article_or_capital(run):
    beams = ["Book a flight ticket to London", "Book a flight ticket to London.",
             "Book the flight ticket to London", "Book flight tickets to London"]
    corrected, full, edits = run(PAPER, *beams)
    assert corrected == "book flight ticket to London"
    assert full == PAPER
    assert edits == []
    # The same beams without boundary information show the original problem.
    assert run(PAPER, *beams, boundaries=False)[0] == "Book a flight ticket to London"


def test_real_errors_at_and_away_from_the_boundary_are_still_fixed(run):
    corrected, full, _ = run("Hôm qua tôi go to school and I has a exam",
                             "Went to school and I had an exam.")
    assert corrected == "went to school and I had an exam."       # go -> Went keeps lower case
    assert full == "Hôm qua tôi went to school and I had an exam."


def test_article_inside_an_english_run_is_kept(run):
    corrected, _, _ = run("Tôi nghĩ she is teacher", "She is a teacher")
    assert corrected == "she is a teacher"


def test_true_sentence_starts_are_still_capitalised(run):
    assert run("she go to school", "She goes to school.")[0] == "She goes to school."
    assert run("Tôi mệt quá. she go home", "She goes home.")[1] == "Tôi mệt quá. She goes home."


def test_original_capital_is_kept(run):
    assert run("Tôi thích Football lắm", "football")[0] == "Football"


def test_pronoun_i_is_always_capital(run):
    assert run("Tôi nghĩ i like football", "I like football")[0] == "I like football"
