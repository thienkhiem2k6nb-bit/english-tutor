"""Tests for the metric code (no model weights)."""

import numpy as np
import pytest

from experiments.evaluate import Aligner, errant_counts, gleu_score, gleu_table, load_m2, prf, select, write_m2


@pytest.fixture(scope="module")
def aligner():
    return Aligner()


def test_gleu_perfect_and_unchanged():
    src, ref = ["he go to the school every day"], ["he goes to the school every day"]
    assert gleu_score(gleu_table(src, ref, [ref])) == pytest.approx(1.0)
    assert gleu_score(gleu_table(src, src, [ref])) < 1.0


def test_errant_counts_pick_best_annotator():
    counts = errant_counts([{(0, 1, "a")}], [{0: {(2, 3, "b")}, 1: {(0, 1, "a")}}])
    assert counts.tolist() == [[1, 0, 0]]
    assert prf(1, 0, 0) == (1.0, 1.0, 1.0)


def test_m2_roundtrip(tmp_path):
    gold = [{0: {(1, 2, "goes"), (3, 3, "the")}, 1: set()}]
    write_m2(tmp_path / "g.m2", ["he go to school"], gold)
    assert load_m2(tmp_path / "g.m2") == (["he go to school"], gold)


def test_filtering_cannot_add_edits_outside_top1(aligner):
    src = "She go to school yesterday ."
    beams = [(src, -0.30), ("She went to school yesterday .", -0.31),
             ("She went to school yesterday .", -0.32)]
    edits = aligner.candidate_edits(src, beams)
    assert select(aligner, src, beams, edits, "top1", 0.5, 0.1) == src
    assert select(aligner, src, beams, edits, "filtering", 0.5, 0.1) == src
    assert select(aligner, src, beams, edits, "voting", 0.5, 0.1) == "She went to school yesterday ."


def test_generation_resumes_after_crash(tmp_path, monkeypatch):
    from experiments import evaluate

    calls = []

    def fake(lm, cfg, sentences, n):
        if len(calls) == 1:
            calls.append("crash")
            raise RuntimeError("GPU lost")
        calls.append(list(sentences))
        return [[[s, 0.0]] for s in sentences]

    monkeypatch.setattr(evaluate, "generate_quiet", fake)
    partial = tmp_path / "c.partial"
    with pytest.raises(RuntimeError):
        evaluate.generate_resumable(None, None, list("abcde"), 1, 2, partial)
    beams, _ = evaluate.generate_resumable(None, None, list("abcde"), 1, 2, partial)
    assert [b[0][0] for b in beams] == list("abcde")
    assert calls == [["a", "b"], "crash", ["c", "d"], ["e"]]


def test_paired_bootstrap_ci_and_p_value():
    from experiments.paper_experiments import paired_bootstrap, prf_metric

    base = np.tile([1.0, 1.0, 1.0], (200, 1))          # tp, fp, fn per sentence
    better = np.tile([2.0, 0.0, 0.0], (200, 1))
    out = paired_bootstrap({"top1": base, "voting": better, "filtering": base.copy()},
                           prf_metric, samples=200)
    assert out["top1"]["ci"].tolist() == [[50, 50]] * 3
    assert out["voting"]["delta_ci"].tolist() == [[50, 50]] * 3
    assert out["voting"]["p"] == pytest.approx([2 / 201] * 3)
    assert out["filtering"]["p"].tolist() == [1.0] * 3     # no difference at all


def test_paired_bootstrap_is_reproducible_and_brackets_noise():
    from experiments.paper_experiments import paired_bootstrap, prf_metric

    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 3, (100, 3)).astype(float), rng.integers(0, 3, (100, 3)).astype(float)
    one = paired_bootstrap({"top1": a, "voting": b}, prf_metric, samples=300)
    two = paired_bootstrap({"top1": a, "voting": b}, prf_metric, samples=300)
    assert np.array_equal(one["voting"]["ci"], two["voting"]["ci"])
    assert np.all(one["voting"]["delta_ci"][:, 0] < one["voting"]["delta_ci"][:, 1])
    assert np.all((one["voting"]["p"] > 0) & (one["voting"]["p"] <= 1))


def test_m2_scorer_port():
    from experiments.m2 import SRC, m2_counts

    if not SRC.is_dir():
        pytest.skip("m2scorer not cloned into third_party/ (see README)")

    src = ["he go to school ."]
    gold = [{0: [(1, 2, "go", ["goes"])]}]
    assert m2_counts(["he goes to school ."], src, gold).tolist() == [[1, 0, 0]]
    assert m2_counts(src, src, gold).tolist() == [[0, 0, 1]]
