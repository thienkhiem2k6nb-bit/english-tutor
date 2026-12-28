"""Candidate qualitative examples (8-20 words, Top-1 != Voting) -> results/qualitative_candidates.md

  .venv/bin/python -m experiments.pick_examples            # after `python -m experiments.paper_experiments table2`
"""

from __future__ import annotations

from experiments.evaluate import Aligner, errant_counts, gleu_from_stats, gleu_table
from experiments.paper_experiments import DATA, OUT, T, TAU, Bench, beam_file, json, read_lines
from tutor.pipeline import apply_edits, softmax_weights

BUCKETS = {
    1: "Good 1: unnecessary Top-1 edit avoided (CoNLL-2014)",
    2: "Good 2: keeps a correct fix with higher precision (CoNLL-2014)",
    3: "Failure 3: valid Top-1 edit dropped, support < τ (CoNLL-2014)",
    4: "Failure 4: Top-1 rewrite scores higher GLEU (JFLEG)",
}


def outputs(ds):
    return {m: read_lines(DATA / ds / "pipeline" / f"{m}.txt") for m in ("top1", "voting")}


def readable(src, top1, vote):
    return top1 != vote and 8 <= len(src.split()) <= 20


def support(aligner, src, beams):
    """S(e) of every atomic edit, exactly as pipeline.vote_edits sums it."""
    weights = softmax_weights([s for _, s in beams], T)
    edits = aligner.candidate_edits(src, beams)
    table: dict = {}
    for es, w in zip(edits, weights):
        for e in {e.key: e for e in es}.values():
            table[e.key] = table.get(e.key, 0.0) + w
    return table, edits


def conll_cases(aligner):
    bench, out = Bench("conll14", aligner), outputs("conll14")
    beams = json.loads(beam_file("conll14", 4).read_text())["beams"]
    found = {1: [], 2: [], 3: []}
    for i, src in enumerate(bench.src):
        top1, vote = out["top1"][i], out["voting"][i]
        if not readable(src, top1, vote):
            continue
        gold = bench.errant_gold[i]
        e_top, e_vote = aligner.scoring_edits(src, top1), aligner.scoring_edits(src, vote)
        (tp1, fp1, _), (tpv, fpv, fnv) = errant_counts([e_top], [gold])[0], errant_counts([e_vote], [gold])[0]
        best = max(gold.values(), key=lambda g: len(e_vote & g) - len(e_vote - g))
        reference = " ".join(apply_gold(aligner, src, best))
        row = (src, top1, vote, reference)
        missed = (e_top & best) - e_vote
        if missed:
            table, edits = support(aligner, src, beams[i])
            low = [e for e in edits[0] if table[e.key] < TAU
                   and any(e.start <= end and start <= e.end for start, end, _ in missed)]
            if low:
                note = "; ".join(f"{aligner.doc(src)[e.start:e.end].text or '∅'}→{e.replacement or '∅'} "
                                 f"S={table[e.key]:.2f}" for e in low)
                found[3].append(((-len(missed), fpv, len(src.split())), row, note))
        elif fpv < fp1 and tpv >= tp1:
            exact = fpv == 0 and fnv == 0
            found[1].append(((not exact, -(fp1 - fpv), len(src.split())), row,
                             "matches reference" if exact else "partly correct"))
            if tpv >= 1:
                gain = tpv / (tpv + fpv) - tp1 / (tp1 + fp1)
                found[2].append(((-gain, -tpv, len(src.split())), row, f"correct edits kept: {tpv}"))
    return found


def apply_gold(aligner, src, edits):
    tokens = src.split()
    for start, end, cor in sorted(edits, reverse=True):
        if start >= 0:
            tokens[start:end] = cor.split()
    return tokens


def jfleg_cases(aligner):
    bench, out = Bench("jfleg", aligner), outputs("jfleg")
    tables = {m: gleu_table(bench.src, out[m], bench.refs) for m in out}

    def sentence_gleu(table, i):
        stats = table[i].copy()
        stats[stats == 0] = 1                        # smoothing, as in gleu.py --sent
        return float(gleu_from_stats(stats).mean())

    found = []
    for i, src in enumerate(bench.src):
        top1, vote = out["top1"][i], out["voting"][i]
        if not readable(src, top1, vote):
            continue
        a, b = sentence_gleu(tables["top1"], i), sentence_gleu(tables["voting"], i)
        if a > b:
            found.append(((b - a, len(src.split())), (src, top1, vote, bench.refs[0][i]),
                          f"sentence GLEU {a * 100:.1f} vs {b * 100:.1f}"))
    return found


def main():
    aligner = Aligner()
    found = conll_cases(aligner)
    found[4] = jfleg_cases(aligner)
    cell = lambda s: s.replace("|", "\\|")
    lines = ["# Qualitative candidates (pipeline.py outputs, N=4, T=0.1, τ=0.5)", "",
             "Automatically selected: read each row before using it. JFLEG gold = reference 1 of 4.", "",
             "| Case Type | Learner Input | CoEdIT Top-1 | N-best Edit Voting | Gold Reference |",
             "|---|---|---|---|---|"]
    used: set = set()
    for bucket, title in BUCKETS.items():
        rows = [r for r in sorted(found[bucket], key=lambda r: r[0]) if r[1][0] not in used][:5]
        if not rows:
            lines.append(f"| {title} | (no sentence matched) | | | |")
        for k, (_, row, note) in enumerate(rows, 1):
            used.add(row[0])
            lines.append(f"| {title} #{k} ({note}) | " + " | ".join(map(cell, row)) + " |")
        print(f"bucket {bucket}: {len(found[bucket])} matches, {len(rows)} written")
    (OUT / "qualitative_candidates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
