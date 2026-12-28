"""Paper experiments (seed 42). Run the sub-commands from the project root:

  import    copy the team's data, N=4 beams and outputs into the project
  check     do today's libraries reproduce the team's N=4 beams? (first 40 sentences)
  latency   CPU latency, batch 1, fixed 100-sentence subset per data set, N = 2 4 8 12
  generate  CPU beams for the whole data sets (resumable), e.g. --N 2 8 12
  table2    P/R/F0.5/GLEU, paired-bootstrap 95% CI and p-values (N=4)
  sweep     sensitivity_N_latency.csv and the N figure (uses whatever is cached)
  figure    grouped bar chart from table2 results

Generation settings follow the paper's N=4 run: CPU, float32, batch 8, do_sample=False,
early_stopping=True, max 256 input / 128 output tokens.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np

from experiments.evaluate import Aligner, errant_counts, gleu_from_stats, gleu_score, gleu_table, load_m2, select
from experiments.m2 import load_gold, m2_counts
from tutor.pipeline import Config

SEED, B, TAU, T = 42, 1000, 0.5, 0.1
NS = [2, 4, 8, 12]
METHODS = ("top1", "filtering", "voting")
LABEL = {"top1": "CoEdIT Top-1", "filtering": "N-best Edit Filtering", "voting": "N-best Edit Voting"}
DATASETS = ("conll14", "jfleg")
ROOT = Path(__file__).resolve().parent.parent      # the project folder
DATA, CACHE, OUT = ROOT / "data" / "paper", ROOT / "eval_cache", ROOT / "results"
TEAM = Path.home() / "Downloads" / "NBest_Edit_Voting_Filtering_Research"
TEAM_NAME = {"top1": "coedit__top1", "filtering": "coedit__filter_t0.5_soft0.1",
             "voting": "coedit__vote_t0.5_soft0.1"}


def read_lines(path) -> list:
    return Path(path).read_text(encoding="utf-8").rstrip("\n").split("\n")


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def beam_file(ds: str, n: int) -> Path:
    return CACHE / f"paper_{ds}_N{n}.json"


def sources_of(ds: str) -> list:
    return read_lines(DATA / ds / "source.txt")


# ═════════════════════════════════ import ══════════════════════════════════════
def cmd_import(args) -> None:
    team = Path(args.team)
    for ds in DATASETS:
        (DATA / ds).mkdir(parents=True, exist_ok=True)
        for f in (team / "data" / ds).iterdir():
            shutil.copy2(f, DATA / ds / f.name)
        records = [json.loads(x) for x in read_lines(team / "results" / "nbest" / f"{ds}__coedit__b4n4.jsonl")]
        records.sort(key=lambda r: r["id"])
        assert [r["source"] for r in records] == sources_of(ds), f"{ds}: beams do not match sources"
        # All N candidates are kept (as in the paper), so Top-1 is always the first beam.
        beams = [[[h.strip(), s] for h, s in zip(r["hyps"], r["scores"])] for r in records]
        meta = json.loads((team / "results" / "nbest" / f"{ds}__coedit__b4n4.meta.json").read_text())
        save_json(beam_file(ds, 4), {"beams": beams, "device": "cpu (team run)", "meta": meta})
        for variant, folder in (("team_historical", team / "results" / "outputs" / ds),
                                ("team_fixed", team / "runs" / "main" / ds)):
            dest = DATA / ds / variant
            dest.mkdir(exist_ok=True)
            for method, name in TEAM_NAME.items():
                shutil.copy2(folder / f"{name}.txt", dest / f"{method}.txt")
        print(f"{ds}: {len(beams)} sentences, beams cut at 128 tokens (kept): "
              f"{sum(map(sum, (r['truncated'] for r in records)))}")


# ═══════════════════════════════ generation ════════════════════════════════════
class Generator:
    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch, self.cfg = torch, Config()
        torch.manual_seed(SEED)
        self.tok = AutoTokenizer.from_pretrained(self.cfg.gec_model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.cfg.gec_model, dtype=torch.float32).eval()

    def __call__(self, sentences: list, n: int) -> list:
        enc = self.tok([self.cfg.gec_prefix + s for s in sentences], return_tensors="pt", padding=True,
                       truncation=True, max_length=self.cfg.max_input_tokens)
        with self.torch.inference_mode():
            out = self.model.generate(
                **enc, num_beams=n, num_return_sequences=n, do_sample=False, early_stopping=n > 1,
                max_new_tokens=self.cfg.max_output_tokens, output_scores=True, return_dict_in_generate=True)
        texts = self.tok.batch_decode(out.sequences, skip_special_tokens=True)
        if n > 1:
            scores = out.sequences_scores.tolist()
        else:                        # greedy search reports no beam score: same definition by hand
            step = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
            length = (out.sequences[:, 1:] != self.tok.pad_token_id).sum(1)
            scores = (step.nan_to_num(neginf=0.0).sum(1) / length).tolist()
        return [[[texts[j].strip(), scores[j]] for j in range(k * n, (k + 1) * n)]
                for k in range(len(sentences))]

    def info(self) -> dict:
        import platform

        import transformers
        return {"device": "cpu", "dtype": "float32", "torch": self.torch.__version__,
                "transformers": transformers.__version__, "threads": self.torch.get_num_threads(),
                "machine": platform.machine()}


def cmd_check(args) -> None:
    gen = Generator()
    for ds in DATASETS:
        ref = json.loads(beam_file(ds, 4).read_text())["beams"]
        src = sources_of(ds)
        order = sorted(range(len(src)), key=lambda i: len(src[i].split()))  # team's bucketing
        ids = order[len(order) // 2: len(order) // 2 + 40]
        new = []
        for k in range(0, len(ids), 8):
            new += gen([src[i] for i in ids[k:k + 8]], 4)
        same_top = sum(a[0][0] == ref[i][0][0] for a, i in zip(new, ids))
        same_all = sum([h for h, _ in a] == [h for h, _ in ref[i]] for a, i in zip(new, ids))
        print(f"{ds}: top-1 identical {same_top}/{len(ids)}, all 4 beams identical {same_all}/{len(ids)}")


def cmd_latency(args) -> None:
    gen = Generator()
    for ds in DATASETS:
        src = sources_of(ds)
        subset = sorted(random.Random(SEED).sample(range(len(src)), args.subset))
        for n in args.N:
            path = OUT / f"latency_{ds}_N{n}.json"
            done = json.loads(path.read_text())["ms"] if path.exists() else []
            gen([src[subset[0]]], n)                       # warm-up, not timed
            for i in subset[len(done):]:
                t0 = time.perf_counter()
                gen([src[i]], n)
                done.append((time.perf_counter() - t0) * 1000)
                save_json(path, {"dataset": ds, "N": n, "subset_size": args.subset, "seed": SEED,
                                 "sentence_ids": subset, "ms": done, **gen.info()})
            print(f"{ds} N={n}: mean {np.mean(done):.0f} ms over {len(done)} sentences", flush=True)


def cmd_generate(args) -> None:
    gen = Generator()
    for n in args.N:
        for ds in DATASETS:
            if beam_file(ds, n).exists():
                print(f"{ds} N={n}: cached")
                continue
            src = sources_of(ds)
            order = sorted(range(len(src)), key=lambda i: len(src[i].split()))
            partial = beam_file(ds, n).with_suffix(".partial")
            done = json.loads(partial.read_text()) if partial.exists() else {}
            todo = [i for i in order if str(i) not in done]
            batch = max(1, min(8, 32 // n))                # keep memory bounded for large N
            for k in range(0, len(todo), batch):
                ids = todo[k:k + batch]
                for i, beams in zip(ids, gen([src[i] for i in ids], n)):
                    done[str(i)] = beams
                save_json(partial, done)
                if k // batch % 10 == 0:
                    print(f"{ds} N={n}: {len(done)}/{len(src)}", flush=True)
            save_json(beam_file(ds, n), {"beams": [done[str(i)] for i in range(len(src))],
                                         "batch_size": batch, **gen.info()})
            partial.unlink()
            print(f"{ds} N={n}: done", flush=True)


# ═════════════════════════════════ scoring ═════════════════════════════════════
class Bench:
    """Gold annotations of one data set plus the scorers."""

    def __init__(self, ds: str, aligner: Aligner):
        self.ds, self.aligner, self.src = ds, aligner, sources_of(ds)
        if ds == "conll14":
            _, self.errant_gold = load_m2(DATA / ds / "gold.m2")
            _, self.m2_gold = load_gold(DATA / ds / "gold.m2")
            self.refs = None
        else:
            self.refs = [read_lines(DATA / ds / f"ref{i}.txt") for i in range(4)]
            self.errant_gold = [{k: aligner.scoring_edits(s, r[i]) for k, r in enumerate(self.refs)}
                                for i, s in enumerate(self.src)]

    def outputs(self, n: int) -> tuple:
        """Apply the three methods of pipeline.py to the cached beams: (outputs, post-processing ms)."""
        beams = json.loads(beam_file(self.ds, n).read_text())["beams"]
        t0 = time.perf_counter()
        edits = [self.aligner.candidate_edits(s, b) for s, b in zip(self.src, beams)]
        align_ms = (time.perf_counter() - t0) * 1000 / len(self.src)
        out, ms = {}, {}
        for m in METHODS:
            t0 = time.perf_counter()
            out[m] = [select(self.aligner, s, b, e, m, TAU, T) for s, b, e in zip(self.src, beams, edits)]
            own = (time.perf_counter() - t0) * 1000 / len(self.src)
            ms[m] = 0.0 if m == "top1" else align_ms + own
        return out, ms

    def stats(self, hyps: list) -> dict:
        """Per-sentence sufficient statistics for every metric of this data set."""
        edits = [self.aligner.scoring_edits(s, h) for s, h in zip(self.src, hyps)]
        out = {"ERRANT": errant_counts(edits, self.errant_gold).astype(float)}
        if self.ds == "conll14":
            out["M2"] = m2_counts(hyps, self.src, self.m2_gold)
        else:
            out["GLEU"] = gleu_table(self.src, hyps, self.refs)
        return out


def prf_array(totals: np.ndarray) -> np.ndarray:
    """totals[..., (tp, fp, fn)] -> [..., (P, R, F0.5)] in percent."""
    tp, fp, fn = totals[..., 0], totals[..., 1], totals[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 1.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 1.0)
        f = np.where(p + r > 0, 1.25 * p * r / (0.25 * p + r), 0.0)
    return np.stack([p, r, f], axis=-1) * 100


def paired_bootstrap(stats: dict, metric, baseline: str = "top1", samples: int = B, seed: int = SEED) -> dict:
    """Paired bootstrap over sentences.

    stats: {method: array[n_sentences, ...]}; the same resampled ids are used for all methods.
    metric(method_stats, ids, picks) -> 1-D array of metric values for one resample;
    picks is a shared uniform(0,1) draw per resampled sentence (used to choose a GLEU reference).
    p-value (two-sided): 2*min(#{d<=0}+1, #{d>=0}+1)/(B+1), capped at 1.
    """
    rng = np.random.default_rng(seed)
    n = len(next(iter(stats.values())))
    draws: dict = {m: [] for m in stats}
    for _ in range(samples):
        ids, picks = rng.integers(0, n, n), rng.random(n)
        for m, s in stats.items():
            draws[m].append(metric(s, ids, picks))
    draws = {m: np.array(v) for m, v in draws.items()}
    out = {}
    for m, v in draws.items():
        out[m] = {"ci": np.percentile(v, [2.5, 97.5], axis=0).T}
        if m != baseline:
            d = v - draws[baseline]
            tail = np.minimum((d <= 1e-9).sum(0) + 1, (d >= -1e-9).sum(0) + 1)
            out[m]["delta_ci"] = np.percentile(d, [2.5, 97.5], axis=0).T
            out[m]["p"] = np.minimum(1.0, 2 * tail / (samples + 1))
    return out


def prf_metric(s, ids, picks):
    return prf_array(s[ids].sum(0))


def gleu_metric(table, ids, picks):
    refs = (picks * table.shape[1]).astype(int)
    return np.array([gleu_from_stats(table[ids, refs].sum(0)).item() * 100])


def score(stats: dict) -> list:
    """stats: {method: Bench.stats(...)} -> one row per (scorer, metric, method)."""
    rows = []
    for scorer in next(iter(stats.values())):
        arrays = {m: stats[m][scorer] for m in stats}
        gleu = scorer == "GLEU"
        names = ["GLEU"] if gleu else ["P", "R", "F0.5"]
        boot = paired_bootstrap(arrays, gleu_metric if gleu else prf_metric)
        points = {m: np.array([gleu_score(a) * 100]) if gleu else prf_array(a.sum(0)) for m, a in arrays.items()}
        for m in METHODS:
            for k, name in enumerate(names):
                row = {"scorer": scorer, "metric": name, "method": m, "value": float(points[m][k]),
                       "ci_low": float(boot[m]["ci"][k][0]), "ci_high": float(boot[m]["ci"][k][1])}
                if m != "top1":
                    row |= {"delta": float(points[m][k] - points["top1"][k]),
                            "delta_ci_low": float(boot[m]["delta_ci"][k][0]),
                            "delta_ci_high": float(boot[m]["delta_ci"][k][1]),
                            "p_value": float(boot[m]["p"][k])}
                rows.append(row)
    return rows


# ═════════════════════════════════ table 2 ═════════════════════════════════════
IMPLS = {"pipeline": "pipeline.py (ERRANT all-split edits) on the paper's N=4 beams",
         "team_fixed": "team code after the lost-insertion fix (runs/main)",
         "team_historical": "team outputs before the fix (numbers in the current draft)"}


def cmd_table2(args) -> None:
    aligner, rows = Aligner(), []
    for ds in DATASETS:
        bench = Bench(ds, aligner)
        mine, _ = bench.outputs(4)
        for m in METHODS:
            (DATA / ds / "pipeline").mkdir(exist_ok=True)
            (DATA / ds / "pipeline" / f"{m}.txt").write_text("\n".join(mine[m]) + "\n", encoding="utf-8")
        for impl in IMPLS:
            hyps = {m: read_lines(DATA / ds / impl / f"{m}.txt") for m in METHODS}
            print(f"scoring {ds} / {impl} ...", flush=True)
            for row in score({m: bench.stats(hyps[m]) for m in METHODS}):
                rows.append({"implementation": impl, "dataset": ds, **row})
    OUT.mkdir(exist_ok=True)
    fields = ["implementation", "dataset", "scorer", "metric", "method", "value", "ci_low", "ci_high",
              "delta", "delta_ci_low", "delta_ci_high", "p_value"]
    with (OUT / "table2_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    (OUT / "table2_summary.md").write_text(table2_markdown(rows), encoding="utf-8")
    print((OUT / "table2_summary.md").read_text())


def table2_markdown(rows: list) -> str:
    get = {(r["implementation"], r["dataset"], r["scorer"], r["metric"], r["method"]): r for r in rows}

    def cell(*key):
        r = get[key]
        return f"{r['value']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]"

    lines = [f"Values in %, 95% paired bootstrap CI (B={B}, seed={SEED}); N=4, T={T}, τ={TAU}. "
             "p: two-sided paired bootstrap vs Top-1, not corrected for multiple comparisons."]
    for impl, desc in IMPLS.items():
        lines += ["", f"## {impl}: {desc}"]
        for ds, scorer in (("conll14", "M2"), ("conll14", "ERRANT"), ("jfleg", "ERRANT"), ("jfleg", "GLEU")):
            metrics = ["GLEU"] if scorer == "GLEU" else ["P", "R", "F0.5"]
            title = {"conll14": "CoNLL-2014", "jfleg": "JFLEG"}[ds]
            lines += ["", f"### {title}, {scorer}", "",
                      "| Method | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
            for m in METHODS:
                lines.append(f"| {LABEL[m]} | " + " | ".join(cell(impl, ds, scorer, x, m) for x in metrics) + " |")
            lines += ["", "| Δ vs Top-1 | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
            for m in METHODS[1:]:
                cells = []
                for x in metrics:
                    r = get[impl, ds, scorer, x, m]
                    cells.append(f"{r['delta']:+.2f} [{r['delta_ci_low']:+.2f}, {r['delta_ci_high']:+.2f}], "
                                 f"p={r['p_value']:.3f}")
                lines.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ═════════════════════════════ sweep and figures ═══════════════════════════════
def plt_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    return plt


STYLE = {"top1": ("#7a7a7a", "o", "--"), "filtering": ("#d55e00", "s", "-"), "voting": ("#0072b2", "^", "-")}


def cmd_sweep(args) -> None:
    aligner, rows = Aligner(), []
    for ds in DATASETS:
        bench = Bench(ds, aligner)
        for n in NS:
            if not beam_file(ds, n).exists():
                print(f"MISSING: {ds} N={n} beams (run: generate --N {n})")
                continue
            lat_path = OUT / f"latency_{ds}_N{n}.json"
            lat = json.loads(lat_path.read_text()) if lat_path.exists() else None
            out, post_ms = bench.outputs(n)
            for m in METHODS:
                st = bench.stats(out[m])
                gleu = round(gleu_score(st["GLEU"]) * 100, 2) if "GLEU" in st else ""
                latency = round(float(np.mean(lat["ms"])) + post_ms[m], 1) if lat else ""
                for scorer in ("M2", "ERRANT"):
                    if scorer in st:
                        p, r, f = prf_array(st[scorer].sum(0))
                        rows.append({"dataset": f"{ds}-{scorer}", "N": n, "method": m,
                                     "precision": round(float(p), 2), "recall": round(float(r), 2),
                                     "f05": round(float(f), 2), "gleu": gleu, "latency_ms": latency,
                                     "latency_subset": len(lat["ms"]) if lat else ""})
            print(f"scored {ds} N={n}", flush=True)
    with (OUT / "sensitivity_N_latency.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sweep_figure(rows)


def sweep_figure(rows: list) -> None:
    plt = plt_setup()
    panels = [("conll14-ERRANT", "CoNLL-2014 (ERRANT)"), ("jfleg-ERRANT", "JFLEG (ERRANT)")]
    fig, axes = plt.subplots(3, 2, figsize=(7, 7), sharex=True)
    for col, (ds, title) in enumerate(panels):
        for m in METHODS:
            pts = sorted((r for r in rows if r["dataset"] == ds and r["method"] == m), key=lambda r: r["N"])
            color, marker, line = STYLE[m]
            for row, key in enumerate(("precision", "f05", "latency_ms")):
                xy = [(r["N"], r[key]) for r in pts if r[key] != ""]
                if xy:
                    axes[row, col].plot(*zip(*xy), color=color, marker=marker, ls=line, label=LABEL[m])
        axes[0, col].set_title(title)
        axes[2, col].set_xlabel("Candidate set size N")
        axes[2, col].set_xticks(NS)
    for row, label in enumerate(("Precision (%)", "F0.5 (%)", "Latency (ms/sentence, CPU)")):
        axes[row, 0].set_ylabel(label)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(OUT / "fig_N_sensitivity_latency.png")
    print("wrote results/sensitivity_N_latency.csv and fig_N_sensitivity_latency.png")


def cmd_figure(args) -> None:
    plt = plt_setup()
    with (OUT / "table2_summary.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["implementation"] == args.impl]
    panels = [("conll14", "M2", "F0.5", "CoNLL-2014 M² F0.5"), ("conll14", "ERRANT", "F0.5", "CoNLL-2014 ERRANT F0.5"),
              ("jfleg", "GLEU", "GLEU", "JFLEG GLEU")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8))
    for ax, (ds, scorer, metric, title) in zip(axes, panels):
        for i, m in enumerate(METHODS):
            r = next(r for r in rows if (r["dataset"], r["scorer"], r["metric"], r["method"]) == (ds, scorer, metric, m))
            v, lo, hi = float(r["value"]), float(r["ci_low"]), float(r["ci_high"])
            ax.bar(i, v, color=STYLE[m][0], label=LABEL[m], yerr=[[v - lo], [hi - v]], capsize=3)
            ax.text(i, hi + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_ylim(0, 75)                                  # bars start at zero
    axes[0].set_ylabel("Score (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    fig.savefig(OUT / "fig_grouped_metrics.png")
    print(f"wrote results/fig_grouped_metrics.png ({args.impl})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("import").add_argument("--team", default=str(TEAM))
    sub.add_parser("check")
    p = sub.add_parser("latency")
    p.add_argument("--N", type=int, nargs="+", default=NS)
    p.add_argument("--subset", type=int, default=100)
    sub.add_parser("generate").add_argument("--N", type=int, nargs="+", default=[2, 8, 12])
    sub.add_parser("table2")
    sub.add_parser("sweep")
    sub.add_parser("figure").add_argument("--impl", default="pipeline", choices=list(IMPLS))
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
