"""Evaluate CoEdIT top-1 vs N-best Edit Filtering vs N-best Edit Voting.

  .venv/bin/python evaluate.py                          # JFLEG test, N=4
  .venv/bin/python evaluate.py --num-beams 2 4 8        # RQ3
  .venv/bin/python evaluate.py --tau 0.3 0.5 0.7 --temperature 0.1 1.0
  .venv/bin/python evaluate.py --gold some_file.m2      # CoNLL-2014 / BEA-2019

Candidates are generated once per (data, N) and cached in eval_cache/.
The benchmarks are English only, so Stage-1 LID is NOT applied.

Metrics: ERRANT P/R/F0.5 (same rules as errant_compare) and, with JFLEG, GLEU
(port of jfleg/eval/gleu.py). The official M2 scorer is not reimplemented: run it
on the results/*.hyp.txt files. CIs: paired bootstrap over sentences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pipeline import (Config, Seq2Seq, apply_edits, extract_edits, softmax_weights,
                      vote_edits)

ROOT = Path(__file__).parent
CACHE, RESULTS = ROOT / "eval_cache", ROOT / "results"


# ═══════════════════════════════════ Data ═════════════════════════════════════
def read_lines(path) -> list:
    return Path(path).read_text(encoding="utf-8").rstrip("\n").split("\n")


def load_jfleg(split: str):
    d = ROOT / "data" / "jfleg" / split
    src = read_lines(d / f"{split}.src")
    refs = [read_lines(d / f"{split}.ref{i}") for i in range(4)]
    assert all(len(r) == len(src) for r in refs), "misaligned JFLEG files"
    return src, refs


def load_m2(path):
    """M2 file -> (sources, gold) with gold[i] = {annotator: set of (start, end, cor)}."""
    sources, gold = [], []
    for block in Path(path).read_text(encoding="utf-8").strip().split("\n\n"):
        lines = block.split("\n")
        sources.append(lines[0][2:])
        annotators: dict = {}
        for line in lines[1:]:
            span, etype, cor, *_, who = line[2:].split("|||")
            edits = annotators.setdefault(int(who), set())
            start, end = map(int, span.split())
            if etype not in ("noop", "UNK"):
                edits.add((start, end, "" if cor == "-NONE-" else cor.split("||")[0]))
        gold.append(annotators or {0: set()})
    return sources, gold


# ═══════════════════════════════ Generation ═══════════════════════════════════
def generate(lm: Seq2Seq, cfg: Config, sentences: list, n: int, batch: int) -> list:
    """For every sentence: [(text, length-normalised log-prob), ...] (finished beams)."""
    import torch

    out_all = []
    for i in range(0, len(sentences), batch):
        chunk = [cfg.gec_prefix + s for s in sentences[i:i + batch]]
        enc = lm.tokenizer(chunk, return_tensors="pt", padding=True, truncation=True,
                           max_length=cfg.max_input_tokens).to(lm.device)
        with torch.inference_mode():
            out = lm.model.generate(
                **enc, num_beams=n, num_return_sequences=n,
                max_new_tokens=cfg.max_output_tokens, do_sample=False, length_penalty=1.0,
                output_scores=True, return_dict_in_generate=True)
        texts = lm.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
        scores = out.sequences_scores.float().tolist()
        done = (out.sequences == lm.model.config.eos_token_id).any(dim=1).tolist()
        for k in range(len(chunk)):
            out_all.append([(texts[j].strip(), scores[j])
                            for j in range(k * n, (k + 1) * n) if done[j]])
        print(f"\r  generated {len(out_all)}/{len(sentences)}", end="", flush=True)
    print()
    return out_all


def cached_candidates(args, cfg, sources: list, n: int, model_box: list) -> dict:
    key = json.dumps([cfg.gec_model, cfg.gec_prefix, n, cfg.max_input_tokens,
                      cfg.max_output_tokens, args.batch_size, sources])
    path = CACHE / f"cand_N{n}_{hashlib.sha1(key.encode()).hexdigest()[:12]}.json"
    if path.exists():
        print(f"N={n}: using cache {path.name}")
        return json.loads(path.read_text(encoding="utf-8"))

    if not model_box:
        model_box.append(Seq2Seq(cfg.gec_model, cfg.gec_device))
    lm = model_box[0]
    print(f"N={n}: generating on {lm.device}")
    CACHE.mkdir(exist_ok=True)
    beams, total = generate_resumable(lm, cfg, sources, n, args.batch_size,
                                      path.with_suffix(".partial"))
    # Latency as a learner would feel it: one sentence at a time.
    sample = random.Random(42).sample(sources, min(args.latency_samples, len(sources)))
    lat = []
    for s in sample:
        t = time.perf_counter()
        generate_quiet(lm, cfg, [s], n)
        lat.append(time.perf_counter() - t)
    data = {"beams": beams, "device": lm.device, "dtype": str(lm.model.dtype),
            "batch_size": args.batch_size, "generation_seconds": total,
            "latency_ms_median": float(np.median(lat) * 1000) if lat else None,
            "latency_ms_p95": float(np.percentile(lat, 95) * 1000) if lat else None,
            "latency_samples": len(lat)}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    path.with_suffix(".partial").unlink(missing_ok=True)
    return data


def generate_resumable(lm, cfg, sources: list, n: int, batch: int, partial: Path):
    """Save after every batch, so a crash (e.g. the GPU dropping out) loses little."""
    beams, total = [], 0.0
    if partial.exists():
        saved = json.loads(partial.read_text(encoding="utf-8"))
        beams, total = saved["beams"], saved["seconds"]
        print(f"  resuming at sentence {len(beams)}")
    while len(beams) < len(sources):
        t0 = time.perf_counter()
        beams += generate_quiet(lm, cfg, sources[len(beams):len(beams) + batch], n)
        total += time.perf_counter() - t0
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(json.dumps({"beams": beams, "seconds": total}, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(partial)
        print(f"\r  generated {len(beams)}/{len(sources)}", end="", flush=True)
    print()
    return beams, total


def generate_quiet(lm, cfg, sentences, n):
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        return generate(lm, cfg, sentences, n, len(sentences))


# ═══════════════════════════════ Edit selection ═══════════════════════════════
class Aligner:
    """ERRANT on whitespace-tokenised text."""

    def __init__(self):
        import errant

        self.annotator = errant.load("en")
        self._docs: dict = {}

    def tokenise(self, text: str) -> str:
        return " ".join(t.text for t in self.annotator.nlp.tokenizer(text) if not t.is_space)

    def doc(self, tokenised: str):
        if tokenised not in self._docs:
            self._docs[tokenised] = self.annotator.parse(tokenised)
        return self._docs[tokenised]

    def scoring_edits(self, source: str, target: str) -> set:
        """Standard ERRANT edits (rules merging), as used for gold and hypotheses."""
        edits = self.annotator.annotate(self.doc(source), self.doc(target))
        return {(e.o_start, e.o_end, e.c_str) for e in edits if e.o_str != e.c_str}

    def candidate_edits(self, source: str, beams: list) -> list:
        orig = self.doc(source)
        return [extract_edits(self.annotator, orig, self.doc(self.tokenise(text)), rank)
                if text else [] for rank, (text, _) in enumerate(beams)]


def select(aligner: Aligner, source: str, beams: list, edits: list, method: str,
           tau: float, temperature: float) -> str:
    if not beams:
        return source
    if method == "top1":
        return aligner.tokenise(beams[0][0])
    weights = softmax_weights([s for _, s in beams], temperature)
    chosen = vote_edits(edits, weights, tau)      # fresh S(e) on every call
    if method == "filtering":                     # only edits the top beam proposed
        top = {e.key for e in edits[0]}
        chosen = [e for e in chosen if e.key in top]
    corrected, _, _ = apply_edits(aligner.doc(source), chosen)
    return " ".join(corrected.split())


# ═══════════════════════════════════ Metrics ══════════════════════════════════
def prf(tp, fp, fn, beta=0.5):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0
    return p, r, f


def errant_counts(hyp_edits: list, gold: list) -> np.ndarray:
    """Per-sentence (tp, fp, fn) against the best annotator, like errant_compare."""
    totals, rows = np.zeros(3), []
    for hyp, annotators in zip(hyp_edits, gold):
        best = None
        for who in sorted(annotators):
            ref = annotators[who]
            c = np.array([len(hyp & ref), len(hyp - ref), len(ref - hyp)])
            rank = (prf(*(totals + c))[2], c[0], -c[1], -c[2])
            if best is None or rank > best[0]:
                best = (rank, c)
        totals += best[1]
        rows.append(best[1])
    return np.array(rows)


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) + 1 - n))


def gleu_stats(src: list, hyp: list, ref: list) -> list:
    stats = [len(hyp), len(ref)]
    for n in range(1, 5):
        h, s, r = ngrams(hyp, n), ngrams(src, n), ngrams(ref, n)
        kept_errors = Counter({k: v for k, v in s.items() if k not in r})
        stats.append(max(sum((h & r).values()) - sum((h & kept_errors).values()), 0))
        stats.append(max(len(hyp) + 1 - n, 0))
    return stats


def gleu_from_stats(totals: np.ndarray) -> np.ndarray:
    """totals[..., 10] -> GLEU (0 where any statistic is 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_prec = np.log(totals[..., 2::2] / totals[..., 3::2]).sum(-1) / 4
        score = np.exp(np.minimum(0, 1 - totals[..., 1] / totals[..., 0]) + log_prec)
    return np.where((totals == 0).any(-1), 0.0, score)


def gleu_table(sources, hyps, refs) -> np.ndarray:
    """[sentence, reference, 10]"""
    return np.array([[gleu_stats(s.split(), h.split(), r[i].split()) for r in refs]
                     for i, (s, h) in enumerate(zip(sources, hyps))], dtype=float)


def gleu_score(table: np.ndarray, iterations: int = 500) -> float:
    """Official protocol: one random reference per sentence, mean of 500 runs."""
    n, m, _ = table.shape
    totals = np.zeros((iterations, 10))
    for j in range(iterations):
        rng = random.Random(j * 101)
        picks = [rng.randint(0, m - 1) for _ in range(n)]
        totals[j] = table[np.arange(n), picks].sum(0)
    return float(gleu_from_stats(totals).mean())


def bootstrap(counts: dict, tables: dict, samples: int, seed: int = 42) -> dict:
    """Paired: every method sees the same resampled sentences (and references)."""
    rng = np.random.default_rng(seed)
    methods = list(counts)
    n = len(counts[methods[0]])
    dist = {m: {"f05": [], "gleu": []} for m in methods}
    for _ in range(samples):
        idx = rng.integers(0, n, n)
        picks = rng.integers(0, next(iter(tables.values())).shape[1], n) if tables else None
        for m in methods:
            dist[m]["f05"].append(prf(*counts[m][idx].sum(0))[2])
            if tables:
                dist[m]["gleu"].append(gleu_from_stats(tables[m][idx, picks].sum(0)).item())

    def ci(values):
        return [round(float(x) * 100, 2) for x in np.percentile(values, [2.5, 97.5])]

    out = {}
    for m in methods:
        out[m] = {}
        for metric, values in dist[m].items():
            if not values:
                continue
            out[m][f"{metric}_ci"] = ci(values)
            if m != "top1":
                out[m][f"{metric}_diff_vs_top1_ci"] = ci(
                    np.array(values) - np.array(dist["top1"][metric]))
    return out


# ═══════════════════════════════════ Output ═══════════════════════════════════
def write_m2(path: Path, sources: list, gold: list) -> None:
    """Span/correction M2, readable by errant_compare and m2scorer."""
    blocks = []
    for src, annotators in zip(sources, gold):
        lines = [f"S {src}"]
        for who, edits in sorted(annotators.items()):
            if not edits:
                lines.append(f"A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||{who}")
            lines += [f"A {s} {e}|||X|||{c}|||REQUIRED|||-NONE-|||{who}"
                      for s, e, c in sorted(edits)]
        blocks.append("\n".join(lines))
    path.write_text("\n\n".join(blocks) + "\n\n", encoding="utf-8")


def evaluate(args) -> list:
    cfg = Config()
    if args.gold:
        sources, gold = load_m2(args.gold)
        refs, name = None, Path(args.gold).stem
    else:
        sources, refs = load_jfleg(args.split)
        gold, name = None, f"jfleg-{args.split}"
    if args.limit:
        sources = sources[:args.limit]
        gold = gold and gold[:args.limit]
        refs = refs and [r[:args.limit] for r in refs]
        name += f"-first{args.limit}"

    aligner = Aligner()
    if gold is None:
        print("Annotating references with ERRANT ...")
        gold = [{k: aligner.scoring_edits(s, r[i]) for k, r in enumerate(refs)}
                for i, s in enumerate(sources)]
    RESULTS.mkdir(exist_ok=True)
    write_m2(RESULTS / f"{name}.gold.m2", sources, gold)

    model_box: list = []
    reports = []
    for n in args.num_beams:
        data = cached_candidates(args, cfg, sources, n, model_box)
        beams = data["beams"]
        print(f"N={n}: extracting edits ...")
        edits = [aligner.candidate_edits(s, b) for s, b in zip(sources, beams)]
        for temperature in args.temperature:
            for tau in args.tau:
                counts, tables, rows = {}, {}, {}
                tag = f"{name}_N{n}_T{temperature}_tau{tau}"
                for method in ("top1", "filtering", "voting"):
                    hyps = [select(aligner, s, b, e, method, tau, temperature)
                            for s, b, e in zip(sources, beams, edits)]
                    (RESULTS / f"{tag}_{method}.hyp.txt").write_text(
                        "\n".join(hyps) + "\n", encoding="utf-8")
                    hyp_edits = [aligner.scoring_edits(s, h) for s, h in zip(sources, hyps)]
                    write_m2(RESULTS / f"{tag}_{method}.hyp.m2", sources,
                             [{0: e} for e in hyp_edits])
                    counts[method] = errant_counts(hyp_edits, gold)
                    tp, fp, fn = (int(x) for x in counts[method].sum(0))
                    p, r, f = prf(tp, fp, fn)
                    rows[method] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(p * 100, 2),
                                    "recall": round(r * 100, 2), "f05": round(f * 100, 2),
                                    "sentences_changed": sum(h != s for h, s in zip(hyps, sources))}
                    if refs:
                        tables[method] = gleu_table(sources, hyps, refs)
                        rows[method]["gleu"] = round(gleu_score(tables[method]) * 100, 2)
                for method, ci in bootstrap(counts, tables, args.bootstrap).items():
                    rows[method].update(ci)

                report = {"data": name, "sentences": len(sources), "N": n, "T": temperature,
                          "tau": tau, "model": cfg.gec_model, "lid_applied": False,
                          "bootstrap_samples": args.bootstrap,
                          "sentences_without_finished_beam": sum(not b for b in beams),
                          **{k: v for k, v in data.items() if k != "beams"},
                          "methods": rows}
                (RESULTS / f"{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print_report(report)
                reports.append(report)
    return reports


def print_report(r: dict) -> None:
    print(f"\n{r['data']}  ({r['sentences']} sentences)  N={r['N']} T={r['T']} tau={r['tau']}  "
          f"[{r['device']}, {r['dtype']}, latency median {r['latency_ms_median']:.0f} ms]"
          if r["latency_ms_median"] is not None else f"\n{r['data']} N={r['N']}")
    print(f"{'method':<11}{'P':>7}{'R':>7}{'F0.5':>7}  {'95% CI':<16}{'GLEU':>7}  "
          f"{'95% CI':<16}{'ΔF0.5 vs top1':<18}{'ΔGLEU vs top1'}")
    for name, m in r["methods"].items():
        cells = [f"{name:<11}{m['precision']:>7.2f}{m['recall']:>7.2f}{m['f05']:>7.2f}  "
                 f"{str(m.get('f05_ci', '')):<16}{m.get('gleu', float('nan')):>7.2f}  "
                 f"{str(m.get('gleu_ci', '')):<16}{str(m.get('f05_diff_vs_top1_ci', '')):<18}"
                 f"{m.get('gleu_diff_vs_top1_ci', '')}"]
        print("".join(cells))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="test", choices=["test", "dev"], help="JFLEG split")
    ap.add_argument("--gold", help="M2 file (CoNLL-2014, BEA-2019) instead of JFLEG")
    ap.add_argument("--num-beams", type=int, nargs="+", default=[4])
    ap.add_argument("--tau", type=float, nargs="+", default=[0.5])
    ap.add_argument("--temperature", type=float, nargs="+", default=[0.1])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--latency-samples", type=int, default=50)
    ap.add_argument("--limit", type=int, help="first K sentences only (smoke test)")
    return ap


if __name__ == "__main__":
    evaluate(parser().parse_args())
