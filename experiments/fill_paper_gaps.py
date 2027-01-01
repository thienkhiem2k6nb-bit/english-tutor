"""Results still missing in the paper, without a new CoEdIT run on the whole corpora.

  python -m experiments.fill_paper_gaps sweep    tau sweep (T = 0.1 and uniform weights) on both test sets
  python -m experiments.fill_paper_gaps cases    LID output and FLAN-T5 reply for the four example cases

``sweep`` re-applies voting and filtering to the N=4 beams behind Table 2 (eval_cache/). It is a
sensitivity analysis: tau must not be chosen from it, because these are the test sets. It stops when
the default setting does not reproduce results/experiment/metrics.json.
Writes only new files in results/experiment/: sweep_tau_test.{json,csv} and cases_table.{json,csv}.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments.evaluate import Aligner, gleu_score, select
from experiments.paper_experiments import (B, DATASETS, SEED, T, TAU, Bench, beam_file, gleu_metric,
                                           paired_bootstrap, prf_array, prf_metric)
from experiments.run_experiments import COLUMNS, OUT, TAUS, write

TEMPERATURES = [T, None]                                  # None = uniform weights


# ═══════════════════════════════════ sweep ═════════════════════════════════════
WORKERS = 4                                               # about 1 GB of RAM each


@functools.lru_cache(None)
def prepare(ds: str) -> tuple:
    """Once per worker process: (scoring function with a cache, statistics of Top-1)."""
    aligner = Aligner()
    bench = Bench(ds, aligner)
    beams = json.loads(beam_file(ds, 4).read_text(encoding="utf-8"))["beams"]
    edits = [aligner.candidate_edits(s, b) for s, b in zip(bench.src, beams)]
    cache: dict = {}

    def stats(method, tau, temperature):
        hyps = tuple(select(aligner, s, b, e, method, tau, temperature)
                     for s, b, e in zip(bench.src, beams, edits))
        if hyps not in cache:
            cache[hyps] = bench.stats(list(hyps))
        return cache[hyps]

    return stats, stats("top1", TAU, T)


def sweep_part(part: tuple) -> list:
    ds, method, temperature = part
    (stats, base), rows = prepare(ds), []

    def add(method, tau, temperature, own):
        for scorer, table in own.items():
            gleu = scorer == "GLEU"
            names = ["GLEU"] if gleu else ["P", "R", "F0.5"]

            def point(a):
                return np.array([gleu_score(a) * 100]) if gleu else prf_array(a.sum(0))
            value, reference = point(table), point(base[scorer])
            boot = paired_bootstrap({"top1": base[scorer], method: table}, gleu_metric if gleu else prf_metric)
            for k, name in enumerate(names):
                row = {"dataset": ds, "method": method, "T": "uniform" if temperature is None else temperature,
                       "tau": tau, "scorer": scorer, "metric": name, "value": float(value[k]),
                       "ci_low": float(boot[method]["ci"][k][0]), "ci_high": float(boot[method]["ci"][k][1])}
                if method != "top1":
                    row |= {"delta": float(value[k] - reference[k]),
                            "delta_ci_low": float(boot[method]["delta_ci"][k][0]),
                            "delta_ci_high": float(boot[method]["delta_ci"][k][1]),
                            "p_value": float(boot[method]["p"][k])}
                rows.append(row)

    if method == "top1":
        add("top1", TAU, T, base)
        return rows
    for tau in TAUS:
        add(method, tau, temperature, stats(method, tau, temperature))
    print("done:", *part, flush=True)
    return rows


def cmd_sweep() -> None:
    parts = [(ds, *x) for ds in DATASETS
             for x in [("top1", T), *((m, t) for m in ("filtering", "voting") for t in TEMPERATURES)]]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [r for part in pool.map(sweep_part, parts) for r in part]
    table2 = {(r["dataset"], r["scorer"], r["metric"], r["method"]): r
              for r in json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))["rows"]}
    checked = 0
    for r in rows:
        if r["T"] == T and r["tau"] == TAU:
            old = table2[r["dataset"], r["scorer"], r["metric"], r["method"]]
            for key in ("value", "ci_low", "ci_high"):
                assert abs(r[key] - old[key]) < 1e-3, f"does not reproduce Table 2: {r} vs {old}"
            checked += 1
    print(f"default setting reproduces Table 2 in {checked}/{len(table2)} rows")
    assert checked == len(table2)
    write("sweep_tau_test", rows, K=4, bootstrap_samples=B, seed=SEED, reproduces_table2=True,
          note="sensitivity analysis on the test sets; p-values are not corrected for multiple comparisons")


# ═══════════════════════════════════ cases ═════════════════════════════════════
def benchmark_case(label: str) -> dict:
    """A row of qualitative_candidates.md, e.g. 'Good 1 ... #4'."""
    kind, number = label.split("#")
    for line in (OUT.parent / "qualitative_candidates.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        if len(cells) == 5 and cells[0].startswith(kind) and re.search(rf"#{number}\b", cells[0]):
            return dict(zip(("source", "U", "top1", "voting", "reference"), cells))
    raise SystemExit(f"{label} not found")


def cmd_cases() -> None:
    from tutor.pipeline import Config, ContextBuffer, Dialogue, build_lid

    cfg = Config(dialogue_mode="paper")
    lid, dialogue = build_lid(), Dialogue(cfg)
    logged = {c["conversation"]: c for c in
              json.loads((OUT / "conversations_all.json").read_text(encoding="utf-8"))["conversations"]}

    def reply(history, utterance):
        buffer = ContextBuffer(cfg.context_min_words, cfg.context_max_words)
        for turn in history:
            buffer.add(turn, dialogue.reply(buffer.build(turn), turn))
        return dialogue.reply(buffer.build(utterance), utterance)

    records = []
    for case, label in (("Success: Precision", "Good 1#4"), ("Success: Code-switching", 2),
                        ("Failure: Missed edit", "Failure 3#2"), ("Failure: Complex error", 1)):
        if isinstance(label, int):                         # already logged on the CPU; the reply is run again as a check
            c = logged[label]
            new = reply(c["history"], c[COLUMNS[0]])
            records.append({"case": case, "source": f"hand-written, conversation {label}", "history": c["history"],
                            **{k: c[k] for k in COLUMNS}, "lid_unchanged": None,
                            "reply_rerun": new, "reply_rerun_identical": new == c[COLUMNS[5]]})
        else:
            c = benchmark_case(label)
            u_en = lid(c["U"]).isolated_en
            records.append({"case": case, "source": c["source"], "history": [],
                            **dict(zip(COLUMNS, [c["U"], u_en, c["top1"], c["voting"], c["reference"],
                                                 reply([], c["U"])])),
                            # The corrections were made from U; they hold for U_EN only when LID keeps every word.
                            "lid_unchanged": u_en.split() == c["U"].split()})
    (OUT / "cases_table.json").write_text(json.dumps({
        "flan_t5": {"model": cfg.chat_model, "device": dialogue.lm.device, "dtype": str(dialogue.lm.model.dtype)},
        "note": "benchmark cases: corrections from the cached N=4 beams, no earlier turns in the dialogue",
        "cases": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / "cases_table.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["case", *COLUMNS, "source"], extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    print(json.dumps(records, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sweep", "cases"])
    {"sweep": cmd_sweep, "cases": cmd_cases}[ap.parse_args().cmd]()
