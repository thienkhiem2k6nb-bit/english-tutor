from experiments.export_eval_outputs import benchmark_kind, chosen_annotators, operation, rounded

A, B, C = (0, 1, "x"), (2, 2, "the"), (3, 4, "")


def test_operations():
    assert [operation(e) for e in (A, B, C)] == ["Replacement", "Missing", "Unnecessary"]


def test_example_rules():
    assert benchmark_kind({A, B}, {A}, {0: {A}}) == ("over_correction", 0)
    assert benchmark_kind({A, B}, {A}, {0: {A, B}}) == ("missed_edit", 0)
    assert benchmark_kind({A, B}, {A}, {0: {A}, 1: {A, B}}) == ("missed_edit", 1)     # B is right for someone
    assert benchmark_kind({A}, {A}, {0: {A}}) is None
    assert benchmark_kind({A}, set(), {0: set()}) is None


def test_best_annotator_and_rounding():
    assert chosen_annotators([{A}], [{0: {B}, 1: {A}}]) == [{A}]
    assert rounded({"p_value": 0.00199, "value": 1.2345, "rows": [2.0]}) == {"p_value": 0.002, "value": 1.23, "rows": [2.0]}
