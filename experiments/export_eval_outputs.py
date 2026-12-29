"""Every number, table and figure of the paper's Results section, computed from fresh model output.

  python -m experiments.export_eval_outputs --limit 10 --output-dir eval_smoke      smoke test
  python -m experiments.export_eval_outputs --output-dir eval_outputs               full run

Missing corpora and the M2 scorer are fetched from their official sites. Beams and latencies are
cached in <output-dir>/cache, so an interrupted run continues where it stopped.
Default setting: N=4, T=0.1, tau=0.5, batch 8, seed 42; both models are frozen.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import multiprocessing
import os
import platform
import random
import subprocess
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments import m2
from experiments.evaluate import Aligner, errant_counts, gleu_score, gleu_table, load_m2, prf, read_lines, select
from experiments.paper_experiments import gleu_metric, paired_bootstrap, prf_array, prf_metric, save_json
from experiments.run_experiments import CONVERSATIONS, same
from tutor.pipeline import (Config, ContextBuffer, Corrector, Dialogue, Seq2Seq, build_lid, softmax_weights,
                            vote_edits)

ROOT = Path(__file__).resolve().parent.parent
SEED, BATCH, SAMPLES = 42, 8, 1000
N, T, TAU = 4, 0.1, 0.5
NS = (2, 4, 8)
TAUS = [round(0.3 + 0.1 * i, 1) for i in range(7)]
TEMPERATURES = [0.1, 0.3, 1.0, None]                       # None = uniform weights
LATENCY_SENTENCES = 100
# variant -> (method of select(), temperature)
VARIANTS = {"top1": ("top1", T), "filtering": ("filtering", T), "voting": ("voting", T),
            "voting_uniform": ("voting", None)}
MAIN = ("top1", "filtering", "voting")
LABEL = {"top1": "CoEdIT Top-1 (Baseline)", "filtering": "N-best Edit Filtering",
         "voting": "N-best Edit Voting (Proposed)", "voting_uniform": "N-best Edit Voting (Uniform)"}
TITLE = {"conll14": "CoNLL-2014 test", "jfleg": "JFLEG test", "bea19dev": "BEA-2019 dev", "jflegdev": "JFLEG dev"}
CONLL_URL = "https://www.comp.nus.edu.sg/~nlp/conll14st/conll14st-test-data.tar.gz"
CONLL_SHA = "07771f4653844f2732e1d93a5711181995ff2ae0828016a276ad1e7335c96085"
BEA_URL = "https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz"


# ═══════════════════════════════════ data ══════════════════════════════════════
def fetch_member(url: str, suffix: str, dest: Path) -> None:
    """One file out of an official .tar.gz, without unpacking the rest."""
    print(f"downloading {url}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    archive = dest.with_suffix(".download")
    with urllib.request.urlopen(url, timeout=120) as r:
        archive.write_bytes(r.read())
    with tarfile.open(archive) as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith(suffix))
        dest.write_bytes(tar.extractfile(member).read())
    archive.unlink()


def conll_path(data: Path) -> Path:
    known = [*sorted((data / "conll14").glob("*.m2")), data / "paper/conll14/gold.m2"]
    for path in known:
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == CONLL_SHA:
            return path
    path = data / "conll14" / "official-2014.combined.m2"
    fetch_member(CONLL_URL, "noalt/official-2014.combined.m2", path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CONLL_SHA, "unexpected CoNLL-2014 file"
    return path


def prepare_data(data: Path) -> dict:
    """Fetch what is missing. Returns {"dev": name of the development set, "m2_supported", ...}."""
    conll_path(data)
    if not (data / "jfleg/test/test.src").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/keisks/jfleg",
                        str(data / "jfleg")], check=True)
    info = {"dev": "bea19dev", "m2_supported": True}
    bea = data / "bea19/wi+locness/m2/ABCN.dev.gold.bea19.m2"
    try:
        if not bea.exists():
            fetch_member(BEA_URL, "ABCN.dev.gold.bea19.m2", bea)
    except Exception as exc:
        info |= {"dev": "jflegdev", "dev_reason": f"BEA-2019 dev not available: {exc!r}"}
    try:
        if not m2.SRC.exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/nusnlp/m2scorer",
                            str(m2.SRC.parent)], check=True)
        # Worked example: one correct edit, one missed.
        tiny = m2.m2_counts(["a b x"], ["a b c d"], [{0: [(2, 3, "c", ["x"]), (3, 4, "d", ["y"])]}])
        assert tiny.shape == (1, 3)
    except Exception as exc:
        info |= {"m2_supported": False, "m2_reason": repr(exc)}
    print(json.dumps(info), flush=True)
    return info


def load_data(ds: str, data: Path, limit: int | None) -> dict:
    """{"src", "m2" (gold edits per annotator) or "refs"}; sentences keep the corpus order."""
    if ds in ("conll14", "bea19dev"):
        path = conll_path(data) if ds == "conll14" else data / "bea19/wi+locness/m2/ABCN.dev.gold.bea19.m2"
        src, gold = load_m2(path)
        out = {"src": [s.strip() for s in src], "gold": gold, "refs": None, "m2": m2.load_gold(path)[1]}
    else:
        split = "test" if ds == "jfleg" else "dev"
        folder = data / "jfleg" / split
        out = {"src": read_lines(folder / f"{split}.src"), "gold": None, "m2": None,
               "refs": [read_lines(folder / f"{split}.ref{i}") for i in range(4)]}
        assert all(len(r) == len(out["src"]) for r in out["refs"])
    expected = {"conll14": 1312, "jfleg": 747, "bea19dev": 4384}.get(ds)
    assert expected in (None, len(out["src"])), f"{ds}: {len(out['src'])} sentences, expected {expected}"
    if limit:
        out = {k: (v if v is None else [r[:limit] for r in v] if k == "refs" else v[:limit]) for k, v in out.items()}
    return out


# ═════════════════════════════════ generation ══════════════════════════════════
def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_lm(name: str) -> Seq2Seq:
    """The pipeline's model wrapper, in float16 on the GPU (float32 on the CPU)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    lm = Seq2Seq.__new__(Seq2Seq)
    lm.device = device()
    lm.tokenizer = AutoTokenizer.from_pretrained(name)
    lm.model = AutoModelForSeq2SeqLM.from_pretrained(
        name, dtype=torch.float16 if lm.device == "cuda" else torch.float32).to(lm.device).eval()
    lm.model.requires_grad_(False)
    lm.lock = threading.Lock()
    return lm


def free_gpu() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def beam_search(lm: Seq2Seq, sentences: list, n: int) -> list:
    """Per sentence [[text, sum(logprob) / length], ...], best first; all N candidates are kept."""
    import torch

    cfg = Config()
    enc = lm.tokenizer([cfg.gec_prefix + s for s in sentences], return_tensors="pt", padding=True, truncation=True,
                       max_length=cfg.max_input_tokens).to(lm.device)
    with torch.inference_mode():
        out = lm.model.generate(**enc, num_beams=n, num_return_sequences=n, do_sample=False, early_stopping=True,
                                length_penalty=1.0, max_new_tokens=cfg.max_output_tokens, output_scores=True,
                                return_dict_in_generate=True)
    texts = lm.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
    scores = out.sequences_scores.float().tolist()
    if not all(map(math.isfinite, scores)):
        raise RuntimeError("beam scores are not finite (float16 overflow)")
    return [[[texts[j].strip(), scores[j]] for j in range(k * n, (k + 1) * n)] for k in range(len(sentences))]


def cached_beams(cache: Path, lm: Seq2Seq, ds: str, src: list, n: int) -> Path:
    cfg = Config()
    key = hashlib.sha1(json.dumps([cfg.gec_model, cfg.gec_prefix, n, BATCH, lm.device, cfg.max_input_tokens,
                                   cfg.max_output_tokens, src]).encode()).hexdigest()[:10]
    path = cache / f"beams_{ds}_N{n}_{key}.json"
    if path.exists():
        print(f"{ds} N={n}: cached", flush=True)
        return path
    partial = path.with_suffix(".partial")
    state = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else {"beams": {}, "seconds": 0.0}
    order = [i for i in sorted(range(len(src)), key=lambda i: (len(src[i].split()), i))]
    batches = [order[k:k + BATCH] for k in range(0, len(order), BATCH)]      # the same after a restart
    for b, ids in enumerate(batches):
        if str(ids[-1]) in state["beams"]:
            continue
        t0 = time.perf_counter()
        for i, beams in zip(ids, beam_search(lm, [src[i] for i in ids], n)):
            state["beams"][str(i)] = beams
        state["seconds"] += time.perf_counter() - t0
        if b % 20 == 19:
            save_json(partial, state)
            print(f"{ds} N={n}: {len(state['beams'])}/{len(src)}", flush=True)
    save_json(path, {"dataset": ds, "N": n, "model": cfg.gec_model, "device": lm.device,
                     "dtype": str(lm.model.dtype), "batch_size": BATCH, "seconds": state["seconds"],
                     "beams": [state["beams"][str(i)] for i in range(len(src))]})
    partial.unlink(missing_ok=True)
    print(f"{ds} N={n}: {len(src)} sentences, {state['seconds']:.0f} s", flush=True)
    return path


def measure_latency(cache: Path, lm: Seq2Seq, aligner: Aligner, sources: dict) -> dict:
    """One sentence at a time. All N are timed on each sentence, in rotating order, so that neither
    machine load nor the position in the loop favours one N.
    Voting time covers parsing, edit extraction and the vote, with nothing cached."""
    cfg_key = hashlib.sha1(json.dumps(["rotating", lm.device, sources]).encode()).hexdigest()[:10]
    path = cache / f"latency_{cfg_key}.json"
    if path.exists():
        return json.loads(path.read_text())
    out = {}
    for ds, src in sources.items():
        ids = sorted(random.Random(SEED).sample(range(len(src)), min(LATENCY_SENTENCES, len(src))))
        ms = {n: {"generation": [], "voting": []} for n in NS}
        for step, i in enumerate([ids[0], *ids]):                          # the first pass is a warm-up
            for n in NS[step % len(NS):] + NS[:step % len(NS)]:
                aligner._docs.clear()
                t0 = time.perf_counter()
                beams = beam_search(lm, [src[i]], n)[0]
                t1 = time.perf_counter()
                select(aligner, src[i], beams, aligner.candidate_edits(src[i], beams), "voting", TAU, T)
                if step:
                    ms[n]["generation"].append((t1 - t0) * 1000)
                    ms[n]["voting"].append((time.perf_counter() - t1) * 1000)
        rows = {}
        for n, v in ms.items():
            total = np.add(v["generation"], v["voting"])
            rows[str(n)] = {"median_ms": float(np.median(total)), "p95_ms": float(np.percentile(total, 95)),
                            "generation_median_ms": float(np.median(v["generation"])),
                            "generation_p95_ms": float(np.percentile(v["generation"], 95)),
                            "voting_median_ms": float(np.median(v["voting"])), "sentences": len(ids)}
        out[ds] = rows
        print(f"latency {ds}: " + ", ".join(f"N={n} {r['median_ms']:.0f} ms" for n, r in rows.items()), flush=True)
    save_json(path, out)
    return out


# ═══════════════════════════════════ scoring ═══════════════════════════════════
def operation(edit) -> str:
    """ERRANT operation of (start, end, correction): Missing, Unnecessary or Replacement."""
    start, end, correction = edit
    return "Missing" if start == end else "Replacement" if correction else "Unnecessary"


def chosen_annotators(hyps: list, gold: list) -> list:
    """The annotator errant_counts() compares each sentence with."""
    totals, out = np.zeros(3), []
    for hyp, annotators in zip(hyps, gold):
        best = None
        for who in sorted(annotators):
            ref = annotators[who]
            c = np.array([len(hyp & ref), len(hyp - ref), len(ref - hyp)])
            rank = (prf(*(totals + c))[2], c[0], -c[1], -c[2])
            if best is None or rank > best[0]:
                best = (rank, c, ref)
        totals += best[1]
        out.append(best[2])
    return out


def error_breakdown(ds: str, src: list, gold: list, edits: list, beams: list, hyp: dict) -> list:
    """Per method and operation: what happened to the candidate edits, and TP / FP / FN."""
    rows = []
    for v in VARIANTS:
        method, temperature = VARIANTS[v]
        refs = chosen_annotators(hyp[v], gold)
        count: dict = {}

        def add(op, column, k=1):
            for name in ("All", op):
                count[name, column] = count.get((name, column), 0) + k

        for i in range(len(src)):
            # Selection level: atomic edits, as the vote sees them.
            if method == "top1":
                pool = kept = {e.key for e in edits[i][0]} if edits[i] else set()
                support = {}
            else:
                weights = softmax_weights([s for _, s in beams[i]], temperature)
                everything = vote_edits(edits[i], weights, TAU, method)
                kept = {e.key for e in everything}
                pool = {e.key for c in (edits[i][:1] if method == "filtering" else edits[i]) for e in c}
                support = {}
                for c, w in zip(edits[i], weights):
                    for key in {e.key for e in c}:
                        support[key] = support.get(key, 0.0) + w
            for key in pool:
                add(operation(key), "candidate_edits")
                if key in kept:
                    add(operation(key), "kept_edits")
                else:
                    add(operation(key), "filtered_below_tau" if support[key] < TAU - 1e-9 else "filtered_overlap")
            # Scoring level: merged ERRANT edits of the output against the gold edits.
            right = set().union(*gold[i].values())
            top, mine = hyp["top1"][i], hyp[v][i]
            for column, group in (("TP", mine & refs[i]), ("FP", mine - refs[i]), ("FN", refs[i] - mine),
                                  ("top1_wrong_edits_removed", (top - mine) - right),
                                  ("top1_correct_edits_lost", (top - mine) & right),
                                  ("new_correct_edits", (mine - top) & right),
                                  ("new_wrong_edits", (mine - top) - right)):
                for e in group:
                    add(operation(e), column)
            for op in {"All", *map(operation, mine)} if mine else ():
                count[op, "sentences_changed"] = count.get((op, "sentences_changed"), 0) + 1
        for op in ("All", "Missing", "Replacement", "Unnecessary"):
            get = lambda c: count.get((op, c), 0)
            rows.append({"dataset": TITLE[ds], "method": LABEL[v], "error_operation": op, "sentences": len(src),
                         "sentences_changed": get("sentences_changed"), "candidate_edits": get("candidate_edits"),
                         "kept_edits": get("kept_edits"),
                         "filtered_edits": get("filtered_below_tau") + get("filtered_overlap"),
                         **{c: get(c) for c in ("filtered_below_tau", "filtered_overlap", "TP", "FP", "FN")},
                         **dict(zip(("P", "R", "F0.5"), map(float, prf_array(np.array(
                             [get("TP"), get("FP"), get("FN")], dtype=float))))),
                         **{c: get(c) for c in ("top1_wrong_edits_removed", "top1_correct_edits_lost",
                                                "new_correct_edits", "new_wrong_edits")}})
    return rows


def score_dataset(ds: str, data_dir: str, limit: int | None, files: dict, m2_supported: bool) -> dict:
    """All metrics of one data set, from the cached beams. ``files``: {N: beam file}."""
    data, aligner = load_data(ds, Path(data_dir), limit), Aligner()
    src, refs = data["src"], data["refs"]
    gold = data["gold"] or [{k: aligner.scoring_edits(s, r[i]) for k, r in enumerate(refs)}
                            for i, s in enumerate(src)]
    known: dict = {}

    def scored(texts):
        for i, t in enumerate(texts):
            if (i, t) not in known:
                known[i, t] = aligner.scoring_edits(src[i], t)
        return [known[i, t] for i, t in enumerate(texts)]

    def outputs(beams, edits, method, tau, temperature):
        return [select(aligner, s, b, e, method, tau, temperature) for s, b, e in zip(src, beams, edits)]

    def statistics(texts):
        out = {"ERRANT": errant_counts(scored(texts), gold).astype(float)}
        if ds == "conll14" and m2_supported:
            out["M2"] = m2.m2_counts(texts, src, data["m2"])
        if refs:
            out["GLEU"] = gleu_table(src, texts, refs)
        return out

    def values(stats):
        return {s: {"GLEU": gleu_score(a) * 100} if s == "GLEU" else
                dict(zip(("P", "R", "F0.5"), map(float, prf_array(a.sum(0))))) for s, a in stats.items()}

    result = {"dataset": ds, "sentences": len(src), "metrics": [], "by_N": [], "grid": [], "breakdown": []}
    for n, path in files.items():
        beams = json.loads(Path(path).read_text(encoding="utf-8"))["beams"]
        assert len(beams) == len(src) and all(len(b) == n for b in beams)
        edits = [aligner.candidate_edits(s, b) for s, b in zip(src, beams)]
        texts = {v: outputs(beams, edits, m, TAU, t) for v, (m, t) in VARIANTS.items() if n == N or v in MAIN}
        stats = {v: statistics(t) for v, t in texts.items()}
        for v in MAIN:
            result["by_N"].append({"N": n, "method": v, **values(stats[v])})
        if n != N:
            continue
        for scorer in stats["top1"]:
            arrays = {v: s[scorer] for v, s in stats.items()}
            metric = gleu_metric if scorer == "GLEU" else prf_metric
            boot = paired_bootstrap(arrays, metric, samples=SAMPLES, seed=SEED)
            for v in VARIANTS:
                point, base = values(stats[v])[scorer], values(stats["top1"])[scorer]
                for k, name in enumerate(point):
                    row = {"scorer": scorer, "metric": name, "method": v, "value": point[name],
                           "ci_low": float(boot[v]["ci"][k][0]), "ci_high": float(boot[v]["ci"][k][1])}
                    if v != "top1":
                        row |= {"delta": point[name] - base[name],
                                "delta_ci_low": float(boot[v]["delta_ci"][k][0]),
                                "delta_ci_high": float(boot[v]["delta_ci"][k][1]), "p_value": float(boot[v]["p"][k])}
                    result["metrics"].append(row)
        for method in ("filtering", "voting"):
            for temperature in TEMPERATURES:
                for tau in TAUS:
                    counts = errant_counts(scored(outputs(beams, edits, method, tau, temperature)), gold)
                    p, r, f = map(float, prf_array(counts.astype(float).sum(0)))
                    result["grid"].append({"method": method, "T": "uniform" if temperature is None else temperature,
                                           "tau": tau, "P": p, "R": r, "F0.5": f})
        result["breakdown"] = error_breakdown(ds, src, gold, edits, beams, {v: scored(t) for v, t in texts.items()})
    print(f"scored {ds}", flush=True)
    return result


# ═════════════════════════════ representative examples ═════════════════════════
COLUMNS = ["Case Type", "Raw Input (U)", "LID Output (U_EN)", "CoEdIT Top-1 (Baseline)",
           "N-best Edit Voting (Y_GEC)", "Reference", "FLAN-T5 Reply (Y_Chat)"]
# What LID should extract from the last turn of each entry of CONVERSATIONS, written by hand.
GOLD_EN = ["book flight ticket to London", "she don't like this movie", "I buyed two book",
           "we is going to the beach", "job interview", "He is very good in math",
           "my teacher explain the lesson very clear", "play football friend every weekends",
           "I am agree with you", "Yesterday go to school and I has a exam"]
RULES = {
    "over_correction": "Success - Precision. Benchmark sentence of 8-20 words that LID leaves unchanged; Voting makes "
                       "at least one edit and equals the edits of one annotator exactly; Top-1 also contains an edit "
                       "that no annotator made.",
    "code_switching": "Success - Code-switching. LID output equals the hand-written English part, that part contains "
                      "an error, and Voting equals the reference (ignoring case and punctuation).",
    "missed_edit": "Failure - Missed edit. Benchmark sentence of 8-20 words that LID leaves unchanged; Top-1 equals "
                   "the edits of one annotator exactly; Voting lacks at least one of them and adds none, "
                   "because its support S(e) is below tau.",
    "complex": "Failure - LID or complex error. First code-switched sentence whose LID output is wrong; if there is "
               "none, the first one whose Voting output differs from the reference.",
}


def benchmark_kind(top: set, vote: set, annotators: dict):
    """(rule, annotator) that the scoring edits of a sentence satisfy, or None."""
    right = set().union(*annotators.values())
    for who, ref in sorted(annotators.items()):
        if vote and vote == ref and top - right:
            return "over_correction", who
        if ref and top == ref and vote < ref:
            return "missed_edit", who
    return None


def pick_examples(lm: Seq2Seq, aligner: Aligner, data: dict, files: dict) -> tuple:
    """Runs LID and both correctors. Returns (cases in table order, record of the search)."""
    cfg = Config(dialogue_mode="paper", edit_mode="voting", boundary_filter=False)       # Algorithm 1 only
    corrector, lid = Corrector.__new__(Corrector), build_lid()
    corrector.cfg, corrector.lm, corrector.annotator = cfg, lm, aligner.annotator
    found, log = {}, {"benchmark_sentences_searched": 0, "code_switched_sentences": len(CONVERSATIONS)}

    def run(text):
        parts = lid(text)
        if not parts.isolated_en:
            return "", None
        return parts.isolated_en, corrector.correct(parts.isolated_en, parts.en_run_starts, parts.boundaries)

    for ds in ("conll14", "jfleg"):
        src, refs = data[ds]["src"], data[ds]["refs"]
        beams = json.loads(files[ds][N].read_text(encoding="utf-8"))["beams"]
        for i, s in enumerate(src):
            if len(found) == 2:
                break
            log["benchmark_sentences_searched"] += 1
            if not 8 <= len(s.split()) <= 20:
                continue
            texts = [select(aligner, s, beams[i], aligner.candidate_edits(s, beams[i]), m, TAU, T)
                     for m in ("top1", "voting")]
            if texts[0] == texts[1]:
                continue
            gold = data[ds]["gold"][i] if data[ds]["gold"] else {
                k: aligner.scoring_edits(s, r[i]) for k, r in enumerate(refs)}
            kind = benchmark_kind(*(aligner.scoring_edits(s, t) for t in texts), gold)
            if not kind or kind[0] in found:
                continue
            u_en, gec = run(s)                              # the same rule on the live pipeline
            if gec is None or not gec["candidates"] or u_en.split() != s.split():
                continue
            top, vote = aligner.tokenise(gec["candidates"][0]["text"]), aligner.tokenise(gec["corrected"])
            if benchmark_kind(aligner.scoring_edits(s, top), aligner.scoring_edits(s, vote), gold) != kind:
                continue
            if refs:
                reference = refs[kind[1]][i].strip()
            else:
                tokens = s.split()
                for a, b, cor in sorted(gold[kind[1]], reverse=True):
                    tokens[a:b] = cor.split()
                reference = " ".join(tokens)
            found[kind[0]] = {"source": f"{TITLE[ds]}, sentence {i + 1}", "history": [], "U": s, "U_EN": u_en,
                              "top1": top, "voting": vote, "reference": reference, "candidates": gec["candidates"]}

    pool = []
    for (history, utterance, reference), english in zip(CONVERSATIONS, GOLD_EN):
        u_en, gec = run(utterance)
        beams = gec["candidates"] if gec else []
        pool.append({"source": "hand-written code-switched sentence", "history": history, "U": utterance,
                     "U_EN": u_en, "top1": beams[0]["text"] if beams else u_en,
                     "voting": gec["corrected"] if gec else u_en, "reference": reference, "candidates": beams,
                     "lid_correct": same(u_en, english),
                     "voting_correct": same(gec["corrected"] if gec else u_en, reference)})
    good = [c for c in pool if c["lid_correct"] and c["voting_correct"] and not same(c["U_EN"], c["reference"])]
    bad = [c for c in pool if not c["lid_correct"]] or [c for c in pool if not c["voting_correct"]]
    if good:
        found["code_switching"] = good[0]
    if bad:
        found["complex"] = bad[0]
    log |= {"code_switched_pool": pool, "rules_without_a_match": [r for r in RULES if r not in found]}
    names = {"over_correction": "Success: Precision (over-correction avoided)",
             "code_switching": "Success: Code-switching", "missed_edit": "Failure: Missed edit (support below τ)",
             "complex": "Failure: LID error" if bad and not bad[0]["lid_correct"] else "Failure: Complex error"}
    return [{"case": names[r], "rule": r, **found[r]} for r in RULES if r in found], log


def add_replies(cases: list) -> None:
    """Y_chat. FLAN-T5 reads the raw turn U and the context buffer, as in run_turn()."""
    cfg = Config(dialogue_mode="paper")
    dialogue = Dialogue.__new__(Dialogue)
    dialogue.cfg, dialogue.lm = cfg, load_lm(cfg.chat_model)
    for case in cases:
        buffer = ContextBuffer(cfg.context_min_words, cfg.context_max_words)
        for turn in case["history"]:
            buffer.add(turn, dialogue.reply(buffer.build(turn), turn))
        case["context"] = buffer.build(case["U"])
        case["reply"] = dialogue.reply(case["context"], case["U"])


# ═══════════════════════════════════ figures ═══════════════════════════════════
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"top1": "#9c9c9c", "filtering": "#f47230", "voting": "#257de0", "voting_uniform": "#00b894"}
MARKER = {"top1": "s", "filtering": "o", "voting": "D", "voting_uniform": "^"}
SHORT = {"top1": "CoEdIT Top-1 (Baseline)", "filtering": "N-best Edit Filtering",
         "voting": "N-best Edit Voting (Proposed)", "voting_uniform": "N-best Edit Voting (Uniform)"}


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#c4c4c4", "axes.titlesize": 9.5,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    return plt


def finish(fig, path: Path, note: str, handles=None, columns: int = 4) -> None:
    fig.tight_layout()
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=columns, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.01, note, ha="center", va="top", fontsize=7.5, color=MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def bars(ax, rows: list, groups: list, methods) -> None:
    """Grouped bars with 95% CI. groups: [(label, scorer, metric)]; the proposed method is in bold."""
    get = {(r["scorer"], r["metric"], r["method"]): r for r in rows}
    width = 0.8 / len(methods)
    for j, m in enumerate(methods):
        for g, (_, scorer, metric) in enumerate(groups):
            r, x = get[scorer, metric, m], g + (j - (len(methods) - 1) / 2) * width
            low, high = max(r["value"] - r["ci_low"], 0), max(r["ci_high"] - r["value"], 0)
            ax.bar(x, r["value"], width * 0.92, color=COLOR[m], yerr=[[low], [high]], error_kw={
                "ecolor": INK, "elinewidth": 0.8, "capsize": 2})
            ax.text(x, r["value"] + high + 1, f"{r['value']:.2f}", ha="center", va="bottom", fontsize=7,
                    fontweight="bold" if m == "voting" else "normal")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.tick_params(axis="x", length=0)
    top = max(r["ci_high"] for r in rows if (r["scorer"], r["metric"]) in {g[1:] for g in groups})
    ax.set_ylim(0, min(top * 1.2 + 2, 115))


def figures(out: Path, scores: dict, latency: dict, dev: str, smoke: str) -> None:
    from matplotlib.patches import Patch, Rectangle

    plt = pyplot()
    folder = out / "figures"
    metrics = {ds: s["metrics"] for ds, s in scores.items()}
    has_m2 = any(r["scorer"] == "M2" for r in metrics["conll14"])
    keys = lambda methods: [Patch(color=COLOR[m], label=SHORT[m]) for m in methods]
    setting = f"N={N}, T={T}, τ={TAU}. Error bars: 95% paired bootstrap CI ({SAMPLES:,} samples).{smoke}"
    prf_groups = lambda scorer: [("Precision", scorer, "P"), ("Recall", scorer, "R"), ("F$_{0.5}$", scorer, "F0.5")]

    # Overview: points with confidence intervals
    panels = [("conll14", "CoNLL-2014 (ERRANT)", prf_groups("ERRANT"))]
    if has_m2:
        panels.append(("conll14", "CoNLL-2014 (M²)", prf_groups("M2")))
    panels.append(("jfleg", "JFLEG (GLEU and ERRANT)", [("GLEU", "GLEU", "GLEU"), *prf_groups("ERRANT")]))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.2), sharey=True,
                             width_ratios=[len(p[2]) for p in panels])
    handles = []
    for ax, (ds, title, groups) in zip(axes, panels):
        get = {(r["scorer"], r["metric"], r["method"]): r for r in metrics[ds]}
        handles = []
        for j, m in enumerate(MAIN):
            rs = [get[s, k, m] for _, s, k in groups]
            y = np.array([r["value"] for r in rs])
            err = [np.maximum(y - [r["ci_low"] for r in rs], 0), np.maximum([r["ci_high"] for r in rs] - y, 0)]
            handles.append(ax.errorbar(np.arange(len(rs)) + (j - 1) * 0.22, y, yerr=err, fmt=MARKER[m], ms=6,
                                       color=COLOR[m], mec="white", mew=0.8, elinewidth=1.5, capsize=2.5, label=SHORT[m]))
        ax.set_xticks(range(len(groups)), [g[0] for g in groups])
        ax.set_title(title)
    axes[0].set_ylabel("Score (%)")
    finish(fig, folder / "dark_red_overview.png", setting, handles)

    # Baseline comparison
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    bars(ax, metrics["conll14"], prf_groups("ERRANT"), MAIN)
    ax.set(ylabel="Score (%)", title="CoNLL-2014 (ERRANT)")
    finish(fig, folder / "blue_1_conll_prf.png", setting, keys(MAIN), 3)
    fig, ax = plt.subplots(figsize=(4.6 if has_m2 else 3.4, 3.2))
    bars(ax, metrics["conll14"], [("ERRANT", "ERRANT", "F0.5"), ("M²", "M2", "F0.5")][:1 + has_m2], MAIN)
    ax.set(ylabel="F$_{0.5}$ (%)", title="CoNLL-2014, F$_{0.5}$")
    finish(fig, folder / "blue_2_conll_f05.png", setting, keys(MAIN), 1 if not has_m2 else 2)
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    bars(ax, metrics["jfleg"], [("", "GLEU", "GLEU")], MAIN)
    ax.set(ylabel="GLEU (%)", title="JFLEG, GLEU")
    finish(fig, folder / "blue_3_jfleg_gleu.png", setting, keys(MAIN), 1)

    # Components
    order = ["conll14", "jfleg", dev]
    fig, axes = plt.subplots(3, 1, figsize=(7, 7.6))
    for ax, (metric, label) in zip(axes, (("P", "Precision (%)"), ("R", "Recall (%)"), ("F0.5", "F$_{0.5}$ (%)"))):
        rows = [{**r, "scorer": ds} for ds in order for r in metrics[ds]
                if r["scorer"] == "ERRANT" and r["metric"] == metric]
        bars(ax, rows, [(TITLE[ds], ds, metric) for ds in order], tuple(VARIANTS))
        ax.set_ylabel(label)
    finish(fig, folder / "black_1_ablation.png", f"ERRANT scores. {setting}",
           keys(VARIANTS), 2)

    # Threshold
    grid = {(ds, g["method"], g["T"], g["tau"]): g for ds in order for g in scores[ds]["grid"]}
    fig, axes = plt.subplots(3, 3, figsize=(8, 7), sharex=True)
    for line, (row, ds) in enumerate(zip(axes, [dev, "conll14", "jfleg"])):
        top = {r["metric"]: r["value"] for r in metrics[ds] if r["scorer"] == "ERRANT" and r["method"] == "top1"}
        for ax, metric in zip(row, ("P", "R", "F0.5")):
            handles = [ax.axhline(top[metric], color=MUTED, lw=1.2, ls=(0, (5, 3)), label=SHORT["top1"])]
            for m in ("filtering", "voting"):
                handles += ax.plot(TAUS, [grid[ds, m, T, t][metric] for t in TAUS], color=COLOR[m], lw=1.8,
                                   marker=MARKER[m], ms=5.5, mec="white", mew=0.8, label=SHORT[m])
            if line == 0:
                ax.set_title({"P": "Precision", "R": "Recall", "F0.5": "F$_{0.5}$"}[metric])
            if line == 2:
                ax.set_xlabel("Threshold τ")
                ax.set_xticks(TAUS)
        row[0].set_ylabel(f"{TITLE[ds]} (%)")
    finish(fig, folder / "black_2_tau_curve.png",
           f"ERRANT scores, N={N}, T={T}. The y-axes do not start at zero.{smoke}", handles, 3)

    # Number of candidates
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.8), sharex=True)
    for row, ds in zip(axes, ("conll14", "jfleg")):
        by = {(r["N"], r["method"]): r for r in scores[ds]["by_N"]}
        for ax, metric in zip(row, ("P", "R", "F0.5")):
            handles = []
            for m in MAIN:
                handles += ax.plot(NS, [by[n, m]["ERRANT"][metric] for n in NS], color=COLOR[m], lw=1.8,
                                   marker=MARKER[m], ms=5.5, mec="white", mew=0.8, label=SHORT[m])
        for key, name, style in (("median_ms", "median", "-"), ("p95_ms", "95th percentile", (0, (4, 2)))):
            y = [latency[ds][str(n)][key] for n in NS]
            row[3].plot(NS, y, color=COLOR["voting"], lw=1.8, ls=style, marker="D", ms=5.5, mec="white", mew=0.8)
            row[3].annotate(name, (NS[-1], y[-1]), xytext=(0, 6), textcoords="offset points", ha="right", fontsize=7.5)
        row[3].set_ylim(0, max(latency[ds][str(n)]["p95_ms"] for n in NS) * 1.18)
        row[0].set_ylabel(f"{TITLE[ds]} (%)")
        row[3].set_ylabel("ms per sentence")
    for ax, title in zip(axes[0], ("Precision", "Recall", "F$_{0.5}$", "Latency (Voting)")):
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("Candidates N")
        ax.set_xticks(NS)
    count = latency["conll14"][str(N)]["sentences"]
    finish(fig, folder / "black_3_n_and_latency.png",
           f"ERRANT scores, T={T}, τ={TAU}; score axes do not start at zero. Latency: beam search and voting, one "
           f"sentence at a time, {count} sentences per data set.{smoke}", handles, 3)

    # Grid search
    names = ["uniform" if t is None else t for t in TEMPERATURES]
    z = np.array([[grid[dev, "voting", t, tau]["F0.5"] for tau in TAUS] for t in names])
    from matplotlib.colors import LinearSegmentedColormap
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(6.4, 3))
    ax.grid(False)
    image = ax.imshow(z, cmap=ramp, aspect="auto")
    span = (z.max() - z.min()) or 1
    for (a, b), value in np.ndenumerate(z):
        ax.text(b, a, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if (value - z.min()) / span > 0.45 else INK)
    for t, tau, style in [(names.index(T), TAUS.index(TAU), "--"), (*np.unravel_index(z.argmax(), z.shape), "-")]:
        ax.add_patch(Rectangle((tau - 0.47, t - 0.46), 0.94, 0.92, fill=False, ec=INK, lw=1.8, ls=style))
    ax.set_xticks(range(len(TAUS)), TAUS)
    ax.set_yticks(range(len(names)), ["Uniform" if n == "uniform" else n for n in names])
    ax.set(xlabel="Threshold τ", ylabel="Temperature T", title=f"N-best Edit Voting, ERRANT F$_{{0.5}}$ on {TITLE[dev]}")
    fig.colorbar(image, label="F$_{0.5}$ (%)")
    finish(fig, folder / "black_4_heatmap_tau_T.png",
           f"N={N}. Solid frame: best cell; dashed frame: setting used in the paper.{smoke}")
    plt.close("all")


# ═══════════════════════════════════ output ════════════════════════════════════
def rounded(x):
    """Two decimals everywhere; p-values keep four."""
    if isinstance(x, dict):
        return {k: round(v, 4) if k == "p_value" else rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return round(x, 2) if isinstance(x, float) else x


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def write_csv(path: Path, rows: list, fields: list) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:             # the BOM lets Excel read Vietnamese
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def environment() -> dict:
    import torch

    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                    if x.startswith("model name")), cpu)
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    packages = ("torch", "transformers", "errant", "spacy", "en_core_web_sm", "numpy", "matplotlib")
    return {"cpu": cpu, "cpu_threads": os.cpu_count(), "gpu": gpu.name if gpu else None,
            "vram_gb": gpu.total_memory / 2 ** 30 if gpu else None, "cuda": torch.version.cuda if gpu else None,
            "ram_gb": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30,
            "os": platform.platform(), "python": platform.python_version(),
            "packages": {p: version(p) for p in packages}}


def export(out: Path, args, info: dict, scores: dict, latency: dict, cases: list, search: dict, seconds: dict) -> None:
    dev, smoke = info["dev"], f" SMOKE TEST: first {args.limit} sentences only." if args.limit else ""
    run = {"smoke_test": bool(args.limit), "limit": args.limit, "N": N, "T": T, "tau": TAU, "seed": SEED,
           "batch_size": BATCH, "bootstrap_samples": SAMPLES, "m2_supported": info["m2_supported"],
           "sentences": {TITLE[ds]: s["sentences"] for ds, s in scores.items()}}
    main = {ds: [r for r in scores[ds]["metrics"] if r["method"] in MAIN] for ds in ("conll14", "jfleg")}
    get = {(ds, r["scorer"], r["metric"], r["method"]): r for ds in main for r in main[ds]}

    def number(*key):
        r = get[key]
        return {"value": r["value"], "ci95": [r["ci_low"], r["ci_high"]]}

    def conll_numbers(scorer):
        return {"conll14_precision_top1": number("conll14", scorer, "P", "top1"),
                "conll14_precision_voting": number("conll14", scorer, "P", "voting"),
                "conll14_f05_top1": number("conll14", scorer, "F0.5", "top1"),
                "conll14_f05_voting": number("conll14", scorer, "F0.5", "voting")}

    def change(*key):
        return {k: get[(*key, "voting")][k] for k in ("delta", "delta_ci_low", "delta_ci_high", "p_value")}

    c3 = {**run, "conll14_scorer": "ERRANT", **conll_numbers("ERRANT"),
          "jfleg_gleu_top1": number("jfleg", "GLEU", "GLEU", "top1"),
          "jfleg_gleu_voting": number("jfleg", "GLEU", "GLEU", "voting"),
          "voting_minus_top1": {"conll14_precision": change("conll14", "ERRANT", "P"),
                                "conll14_f05": change("conll14", "ERRANT", "F0.5"),
                                "jfleg_gleu": change("jfleg", "GLEU", "GLEU")}}
    if info["m2_supported"]:
        c3["conll14_m2"] = conll_numbers("M2")
    write_json(out / "c3_real_numbers.json", rounded(c3))
    write_json(out / "metrics_summary.json", rounded(
        {**run, "note": "Percent. Deltas and p-values: paired bootstrap against Top-1; deltas are computed before "
                        "rounding; p-values are not corrected for multiple comparisons.",
         "results": [{"dataset": TITLE[ds], **r, "method": LABEL[r["method"]]} for ds in main for r in main[ds]]}))
    columns = [(ds, s, k) for ds in main for s, k in dict.fromkeys((r["scorer"], r["metric"]) for r in main[ds])]
    table = []
    for m in MAIN:
        row = {"Method": LABEL[m]}
        for ds, s, k in columns:
            r, name = get[ds, s, k, m], f"{TITLE[ds]} {s if s == k else f'{s} {k}'}"
            row |= {name: f"{r['value']:.2f}", f"{name} 95% CI": f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]"}
        table.append(row)
    write_csv(out / "dark_red_main_table.csv", table, list(table[0]))

    grid = [g for g in scores[dev]["grid"] if g["method"] == "voting"]
    write_json(out / "black_ablation.json", rounded({
        **run, "dev_set": TITLE[dev], "dev_reason": info.get("dev_reason"),
        "components": [{"dataset": TITLE[ds], **r, "method": LABEL[r["method"]]}
                       for ds, s in scores.items() for r in s["metrics"]],
        "tau_sweep_T0.1": [{"dataset": TITLE[ds], **g} for ds, s in scores.items() for g in s["grid"] if g["T"] == T],
        "N_sweep": [{"dataset": TITLE[ds], **r, "latency": latency[ds][str(r["N"])]}
                    for ds in ("conll14", "jfleg") for r in scores[ds]["by_N"]],
        "latency_note": "median_ms and p95_ms: beam search plus edit voting, batch 1; Top-1 costs only the "
                        "generation_* part.",
        "grid_search_dev": scores[dev]["grid"],
        "grid_search_best_voting": max(grid, key=lambda g: g["F0.5"]),
        "grid_search_paper_setting": next(g for g in grid if g["T"] == T and g["tau"] == TAU)}))
    breakdown = [rounded(r) for s in scores.values() for r in s["breakdown"]]
    write_csv(out / "black_error_breakdown.csv", breakdown, list(breakdown[0]))
    write_csv(out / "gold_representative_table.csv", [dict(zip(COLUMNS, (
        c["case"], c["U"], c["U_EN"], c["top1"], c["voting"], c["reference"], c["reply"]))) for c in cases], COLUMNS)
    figures(out, scores, latency, dev, smoke)

    cfg = Config()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    write_json(out / "gray_selection_and_env.json", rounded({
        **run, "selection": {
            "rules": RULES, "order": "the first match in corpus / list order is taken; nothing is chosen by hand",
            "sources": {"benchmark": "CoNLL-2014 test, then JFLEG test; reference = the matching annotator",
                        "code_switched": f"{len(CONVERSATIONS)} illustrative sentences in "
                                         "experiments/run_experiments.py, written by the developers together with "
                                         "their references; not learner data. They had been run through earlier "
                                         "versions of the system before this script was written."},
            "new_participant_data_collected": False,
            "pipeline": "paper mode, Algorithm 1 without the web demo's boundary rule; the GEC side reads U_EN, "
                        "FLAN-T5 reads U and the context buffer",
            "cases": cases, "search": search},
        "environment": environment(), "device": device(), "dtype": "float16" if device() == "cuda" else "float32",
        "models": {"gec": cfg.gec_model, "dialogue": cfg.chat_model, "fine_tuned": False},
        "dev_set": TITLE[dev], "git_commit": commit, "seconds": seconds,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="use only the first LIMIT sentences of every data set (smoke test)")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "eval_outputs")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")
    if str(args.output_dir).startswith("/content/drive") and not Path("/content/drive/MyDrive").is_dir():
        ap.error("Google Drive is not mounted: run drive.mount('/content/drive') first")

    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    out, cache, seconds = args.output_dir, args.output_dir / "cache", {}
    cache.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()

    def lap(name):
        nonlocal clock
        now = time.perf_counter()
        seconds[name], clock = now - clock, now
        print(f"── {name}: {seconds[name]:.0f} s", flush=True)

    info = prepare_data(args.data_dir)
    dev = info["dev"]
    data = {ds: load_data(ds, args.data_dir, args.limit) for ds in ("conll14", "jfleg", dev)}
    lap("data")
    print(f"device: {device()}", flush=True)
    aligner, lm = Aligner(), load_lm(Config().gec_model)
    files = {ds: {n: cached_beams(cache, lm, ds, d["src"], n) for n in ((N,) if ds == dev else NS)}
             for ds, d in data.items()}
    seconds["beam_search_including_cached"] = sum(
        json.loads(p.read_text(encoding="utf-8"))["seconds"] for f in files.values() for p in f.values())
    lap("beams_this_run")
    latency = measure_latency(cache, lm, aligner, {ds: data[ds]["src"] for ds in ("conll14", "jfleg")})
    lap("latency")
    cases, search = pick_examples(lm, aligner, data, files)
    del lm
    free_gpu()                                      # both models do not fit into 4 GB
    add_replies(cases)
    free_gpu()
    lap("examples")
    for rule in search["rules_without_a_match"]:
        print(f"WARNING: no sentence matched the rule '{rule}'" + (" (expected with --limit)" if args.limit else ""))
    # Plain CPU work, one process per data set.
    with ProcessPoolExecutor(min(3, os.cpu_count() or 1), mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {ds: pool.submit(score_dataset, ds, str(args.data_dir), args.limit,
                                {n: str(p) for n, p in f.items()}, info["m2_supported"]) for ds, f in files.items()}
        scores = {ds: j.result() for ds, j in jobs.items()}
    lap("scoring")
    export(out, args, info, scores, latency, cases, search, seconds)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
