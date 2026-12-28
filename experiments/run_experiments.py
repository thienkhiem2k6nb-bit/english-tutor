"""Reproduce the paper's numbers and export them as JSON + CSV (results/experiment/).

  python -m experiments.paper_experiments generate --N 1 2     beams for the K ablation (slow, resumable)
  python -m experiments.run_experiments latency                CPU latency for K = 1 2 4 (slow, resumable)
  python -m experiments.run_experiments conversations          code-switched dialogues, both models
  python -m experiments.run_experiments metrics                CoNLL-2014 and JFLEG, 3 methods, 95% CI
  python -m experiments.run_experiments ablation               P/R/F0.5/latency for K = 1 2 4
  python -m experiments.run_experiments tune                   optional grid search on 500 BEA-2019 dev sentences
  python -m experiments.run_experiments report                 config.json + summary on the console

Both models are frozen. tau and T are fixed before the test sets are touched; ``tune`` only
reads BEA-2019. K = num_beams = num_return_sequences.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import functools
import json
import os
import platform
import random
import re
import subprocess
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.evaluate import Aligner, errant_counts, load_m2, select
from experiments.paper_experiments import (B, DATASETS, LABEL, METHODS, ROOT, SEED, T, TAU, TEAM, Bench, Generator,
                               beam_file, prf_array, read_lines, save_json, score, sources_of)
from tutor.pipeline import Config, ContextBuffer, Dialogue

OUT = ROOT / "results" / "experiment"
KS = (1, 2, 4)
TAUS = [round(0.3 + 0.1 * i, 1) for i in range(7)]
TEMPERATURES = [0.1, 0.3, 1.0, None]                      # None = uniform weights
BEA = ROOT / "data" / "bea19"
# What the specification asks for; JFLEG ERRANT is exported too.
MAIN = [("conll14", "M2", "P"), ("conll14", "M2", "R"), ("conll14", "M2", "F0.5"),
        ("conll14", "ERRANT", "P"), ("conll14", "ERRANT", "R"), ("conll14", "ERRANT", "F0.5"),
        ("jfleg", "GLEU", "GLEU")]


def write(name: str, rows: list, **extra) -> None:
    """The same rows as <name>.json and <name>.csv."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    (OUT / f"{name}.json").write_text(json.dumps({**extra, "rows": rows}, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)}/{name}.json and .csv")


# ══════════════════════════════ quantitative ═══════════════════════════════════
def cmd_metrics(args) -> None:
    aligner, rows = Aligner(), []
    for ds in args.data:
        bench = Bench(ds, aligner)
        hyps, _ = bench.outputs(4)
        for r in score({m: bench.stats(hyps[m]) for m in METHODS}):
            rows.append({"dataset": ds, "sentences": len(bench.src), "K": 4, **r,
                         "ci_half_width": (r["ci_high"] - r["ci_low"]) / 2})
    write("metrics" if len(args.data) == 2 else f"metrics_{args.data[0]}", rows,
          tau=TAU, temperature=T, bootstrap_samples=B, seed=SEED)


def cmd_latency(args) -> None:
    """One sentence at a time. K is alternated within each sentence, so that changes in
    machine load affect all K alike."""
    gen = Generator()
    path = OUT / "latency_raw.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    for ds in DATASETS:
        src = sources_of(ds)
        ids = sorted(random.Random(SEED).sample(range(len(src)), args.subset))
        done = data.setdefault(ds, {"sentence_ids": ids, "ms": {str(k): [] for k in KS}, **gen.info()})
        assert done["sentence_ids"] == ids, "delete latency_raw.json to change the subset"
        for k in KS:
            gen([src[ids[0]]], k)                          # warm-up, not timed
        for i in ids[len(done["ms"][str(KS[-1])]):]:
            new = {}
            for k in KS:
                t0 = time.perf_counter()
                gen([src[i]], k)
                new[str(k)] = (time.perf_counter() - t0) * 1000
            for k, ms in new.items():
                done["ms"][k].append(ms)
            save_json(path, data)
        print(ds, {k: round(float(np.median(v))) for k, v in done["ms"].items()}, "ms (median)", flush=True)


def cmd_ablation(args) -> None:
    aligner, rows = Aligner(), []
    lat_path = OUT / "latency_raw.json"
    latency = json.loads(lat_path.read_text()) if lat_path.exists() else {}
    for ds in args.data:
        bench = Bench(ds, aligner)
        for k in KS:
            hyps, post = bench.outputs(k)
            for m in METHODS:
                stats = bench.stats(hyps[m])
                lat = latency.get(ds, {}).get("ms", {}).get(str(k))
                common = {"dataset": ds, "K": k, "method": m,
                          "generation_ms_median": float(np.median(lat)) if lat else "",
                          "generation_ms_p95": float(np.percentile(lat, 95)) if lat else "",
                          "postprocessing_ms_mean": post[m], "latency_sentences": len(lat or [])}
                for scorer in stats:
                    if scorer == "GLEU":
                        from experiments.evaluate import gleu_score
                        rows.append({**common, "scorer": scorer, "GLEU": gleu_score(stats[scorer]) * 100})
                    else:
                        p, r, f = map(float, prf_array(stats[scorer].sum(0)))
                        rows.append({**common, "scorer": scorer, "P": p, "R": r, "F0.5": f})
    write("ablation_K" if len(args.data) == 2 else f"ablation_K_{args.data[0]}", rows,
          tau=TAU, temperature=T, note="K = num_beams = num_return_sequences; K=1 is greedy search")


def cmd_merge(args) -> None:
    """Join the per-dataset files written by parallel ``--data`` runs."""
    for name in ("metrics", "ablation_K"):
        parts = [json.loads((OUT / f"{name}_{ds}.json").read_text()) for ds in DATASETS]
        rows = [r for p in parts for r in p.pop("rows")]
        write(name, rows, **parts[0])
        for ds in DATASETS:
            for ext in ("json", "csv"):
                (OUT / f"{name}_{ds}.{ext}").unlink()


def cmd_tune(args) -> None:
    gold_path = next(BEA.rglob("ABCN.dev.gold.bea19.m2"))
    sources, gold = load_m2(gold_path)
    ids = json.loads((TEAM / "data" / "bea19dev" / "subset_indices.json").read_text())
    records = [json.loads(x) for x in read_lines(TEAM / "results" / "nbest" / "bea19dev__coedit__b4n4.jsonl")]
    records.sort(key=lambda r: r["id"])
    src, gold = [sources[i] for i in ids], [gold[i] for i in ids]
    assert [r["source"] for r in records] == src, "beams do not match the BEA-2019 subset"
    beams = [[[h.strip(), s] for h, s in zip(r["hyps"], r["scores"])] for r in records]
    aligner = Aligner()
    edits = [aligner.candidate_edits(s, b) for s, b in zip(src, beams)]
    rows, cache = [], {}

    def evaluate(method, tau, temperature):
        hyp = []
        for i, (s, b, e) in enumerate(zip(src, beams, edits)):
            text = select(aligner, s, b, e, method, tau, temperature)
            if (i, text) not in cache:
                cache[i, text] = aligner.scoring_edits(s, text)
            hyp.append(cache[i, text])
        p, r, f = map(float, prf_array(errant_counts(hyp, gold).astype(float).sum(0)))
        rows.append({"method": method, "T": "uniform" if temperature is None else temperature,
                     "tau": tau, "P": p, "R": r, "F0.5": f})

    evaluate("top1", TAU, T)
    for method in METHODS[1:]:
        for temperature in TEMPERATURES:
            for tau in TAUS:
                evaluate(method, tau, temperature)
    write("tuning_bea19dev", rows, scorer="ERRANT", sentences=len(src), seed=SEED, K=4)


# ═════════════════════════════ conversations ═══════════════════════════════════
# (earlier turns, last turn U, reference). References were written by hand before the system
# was run. They correct only the English words of U: what the Vietnamese already says
# ("một" = a, "tôi" = I) must not be added again.
CONVERSATIONS = [
    (["Hi, I am planning a trip with my family next month."],
     "Tôi muốn book một flight ticket to London", "book flight ticket to London"),
    (["Hello, I watched a movie with my sister last night."],
     "Tôi nghĩ she don't like this movie", "she doesn't like this movie"),
    (["I like reading books about history."],
     "Hôm qua I buyed two book ở hiệu sách", "I bought two books"),
    (["The weather is so hot this week."],
     "Cuối tuần này we is going to the beach với gia đình", "we are going to the beach"),
    (["I am a student and I need a part-time job."],
     "Bạn có thể giúp tôi chuẩn bị cho job interview ngày mai không?", "job interview"),
    (["My best friend is in the same class with me."],
     "He is very good in math nên mình hay hỏi bài", "He is very good at math"),
    (["I am learning English at school."],
     "Theo tôi, my teacher explain the lesson very clear", "my teacher explains the lesson very clearly"),
    (["I have a lot of free time on Sunday."],
     "Mình thích play football với friend của mình every weekends", "play football friend every weekend"),
    (["This laptop is very fast but it costs a lot."],
     "I am agree with you nhưng mà giá hơi cao", "I agree with you"),
    (["I was very busy last week."],
     "Yesterday tôi go to school and I has a exam", "Yesterday went to school and I had an exam"),
]
COLUMNS = ["Raw Input (U)", "LID Output (U_EN)", "CoEdIT Top-1", "N-best Edit Voting (Y_GEC)",
           "Reference", "FLAN-T5 Reply (Y_Chat)"]


def same(a: str, b: str) -> bool:
    """Equal up to letter case, punctuation and spacing."""
    def norm(s):
        return re.findall(r"\w+(?:['’]\w+)*", s.lower())
    return norm(a) == norm(b)


def cmd_conversations(args) -> None:
    import torch

    from tutor.pipeline import TutorPipeline
    from tutor.session_store import SessionStore

    torch.manual_seed(SEED)
    # Algorithm 1 exactly as specified: without the extra boundary rule of the web demo.
    cfg = Config(gec_device="cpu", chat_device="cpu", dialogue_mode="paper", edit_mode="voting",
                 boundary_filter=False)
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        tutor = TutorPipeline(cfg, store=SessionStore(Path(tmp) / "s.db"))
        # One beam search per sentence, although each sentence is corrected twice below.
        tutor.corrector.candidates = functools.lru_cache(None)(tutor.corrector.candidates)
        for i, (history, utterance, reference) in enumerate(CONVERSATIONS):
            for turn in history:
                asyncio.run(tutor.run_turn(str(i), turn))
            r = asyncio.run(tutor.run_turn(str(i), utterance))
            lid = tutor.lid(utterance)
            cfg.boundary_filter = True
            demo = tutor.corrector.correct(lid.isolated_en, lid.en_run_starts, lid.boundaries)
            cfg.boundary_filter = False
            gec = r["gec"]
            records.append({
                "conversation": i + 1, "outcome": "success" if same(gec["corrected"], reference) else "failure",
                "history": history, **dict(zip(COLUMNS, [
                    utterance, r["u_en"], gec["candidates"][0]["text"], gec["corrected"], reference, r["reply"]])),
                "context_C": r["context"], "context_words": len(r["context"].split()),
                "candidates": gec["candidates"], "edits_A": gec["edits"],
                "Y_GEC_with_boundary_rule": demo["corrected"],
                "boundary_rule_matches_reference": same(demo["corrected"], reference)})
            print(f"{i + 1}/{len(CONVERSATIONS)} {records[-1]['outcome']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    picked = [r for kind in ("success", "failure") for r in [x for x in records if x["outcome"] == kind][:2]]
    (OUT / "conversations_all.json").write_text(json.dumps({
        "selection": "first 2 successes and first 2 failures, in list order",
        "success": "Y_GEC equals the reference up to case and punctuation; references are "
                   "hand-written by the authors of this script, not from a corpus",
        "picked": [r["conversation"] for r in picked], "conversations": records},
        indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / "conversations.csv").open("w", newline="", encoding="utf-8-sig") as f:   # opens in Excel
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(picked)
    (OUT / "conversations.md").write_text(markdown(picked), encoding="utf-8")
    print(markdown(picked))


def markdown(rows: list) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(str(r[c]).replace("|", "\\|") for c in COLUMNS) + " |" for r in rows]
    return "\n".join(lines) + "\n"


# ═════════════════════════════════ report ══════════════════════════════════════
def system_config() -> dict:
    cfg = Config()

    def revision(model):
        ref = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface")) / "hub" / (
            "models--" + model.replace("/", "--")) / "refs" / "main"
        return ref.read_text().strip() if ref.exists() else None

    def provenance(ds, k):
        path = beam_file(ds, k)
        if not path.exists():
            return None
        meta = json.loads(path.read_text())
        meta.pop("beams")
        return meta

    return {
        "versions_this_machine": {"python": platform.python_version(), **{
            p: version(p) for p in ("torch", "transformers", "spacy", "errant", "numpy")},
            "en_core_web_sm": version("en_core_web_sm")},
        "seed": SEED, "batch_size": 8, "fine_tuning": "none (both models frozen, eval mode)",
        "gec": {"model": cfg.gec_model, "revision": revision(cfg.gec_model), "P_GEC": cfg.gec_prefix,
                "num_beams": cfg.num_beams, "num_return_sequences": cfg.num_return_sequences,
                "max_input_tokens": cfg.max_input_tokens, "max_output_tokens": cfg.max_output_tokens,
                "do_sample": False, "early_stopping": True, "length_penalty": 1.0,
                "temperature_T": T, "tau": TAU},
        "dialogue": {"model": cfg.chat_model, "revision": revision(cfg.chat_model),
                     "prompt": Dialogue.prompt(None, "{C}", "{U}"),
                     "max_input_tokens": cfg.chat_max_input_tokens,
                     "generation": {"max_new_tokens": cfg.chat_max_new_tokens, **Dialogue.GENERATION}},
        "context_buffer": {"min_words": cfg.context_min_words, "max_words": cfg.context_max_words,
                           "weights": ContextBuffer.WEIGHTS,
                           "recency": f"{ContextBuffer.RECENCY_DECAY} ** turns_of_age",
                           "bm25": "BM25Plus, min-max normalised over the turns of the session"},
        "bootstrap": {"samples": B, "paired": True, "interval": "percentile, 95%"},
        "beam_provenance": {f"{ds}_K{k}": provenance(ds, k) for ds in DATASETS for k in KS},
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                     text=True).stdout.strip(),
        "git_uncommitted_changes": bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                                       capture_output=True, text=True).stdout.strip()),
    }


def cmd_report(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = system_config()
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    def flat(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, f"{prefix}{k}.")
            else:
                yield prefix + k, v
    with (OUT / "config.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("key", "value"), *flat(cfg)])
    print("versions:", cfg["versions_this_machine"])
    print("P_GEC   :", repr(cfg["gec"]["P_GEC"]))
    print("FLAN-T5 :", cfg["dialogue"]["generation"], "prompt", repr(cfg["dialogue"]["prompt"]))
    print("context :", cfg["context_buffer"])

    rows = {(r["dataset"], r["scorer"], r["metric"], r["method"]): r
            for r in json.loads((OUT / "metrics.json").read_text())["rows"]}
    print(f"\nK=4, T={T}, tau={TAU}; value ± half the width of the 95% paired-bootstrap CI (%)")
    print(f"{'':<23}" + "".join(f"{x:<14}" for x in
                                ("M2 P", "M2 R", "M2 F0.5", "ERRANT P", "ERRANT R", "ERRANT F0.5", "JFLEG GLEU")))
    for m in METHODS:
        print(f"{LABEL[m]:<23}" + "".join(
            f"{rows[(*k, m)]['value']:.2f} ± {rows[(*k, m)]['ci_half_width']:.2f}".ljust(14) for k in MAIN))
    print("\nDifference to Top-1 [95% CI] and p-value")
    for m in METHODS[1:]:
        for k in MAIN:
            r = rows[(*k, m)]
            print(f"  {LABEL[m]:<23}{k[0]:<8}{k[1]:<7}{k[2]:<5} {r['delta']:+.2f} "
                  f"[{r['delta_ci_low']:+.2f}, {r['delta_ci_high']:+.2f}]  p={r['p_value']:.3f}")
    path = OUT / "ablation_K.json"
    if path.exists():
        print("\nAblation over K")
        for r in json.loads(path.read_text())["rows"]:
            values = f"GLEU {r['GLEU']:.2f}" if "GLEU" in r else f"P {r['P']:.2f}  R {r['R']:.2f}  F0.5 {r['F0.5']:.2f}"
            ms = r["generation_ms_median"]
            print(f"  {r['dataset']:<8} K={r['K']} {r['method']:<10}{r['scorer']:<7}{values:<36}"
                  + (f"{ms:.0f} + {r['postprocessing_ms_mean']:.1f} ms" if ms != "" else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("metrics", "ablation"):
        sub.add_parser(name).add_argument("--data", nargs="+", default=list(DATASETS), choices=DATASETS)
    sub.add_parser("latency").add_argument("--subset", type=int, default=50)
    for name in ("merge", "tune", "conversations", "report"):
        sub.add_parser(name)
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
