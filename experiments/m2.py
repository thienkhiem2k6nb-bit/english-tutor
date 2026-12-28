"""Official NUS M2 scorer (nusnlp/m2scorer, GPL-2) on Python 3, with per-sentence counts.

The scorer is Python 2. ``port()`` performs a purely syntactic conversion into
third_party/m2scorer_py3/ (no change to the scoring logic) and adds one line that
records (correct, proposed, gold) of the chosen annotator for every sentence.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent      # the project folder
SRC = ROOT / "third_party" / "m2scorer" / "scripts"
DST = ROOT / "third_party" / "m2scorer_py3"


def port() -> None:
    DST.mkdir(exist_ok=True)
    for name in ("levenshtein.py", "util.py"):
        lines = []
        for line in (SRC / name).read_text(encoding="utf-8").split("\n"):
            line = re.sub(r"^(\s*)print\s*>>\s*sys\.stderr,\s*(.*)$", r"\1print(\2, file=sys.stderr)", line)
            line = re.sub(r"^(\s*)print\s+(.*)$", r"\1print(\2)", line)
            line = (line.replace(".iteritems()", ".items()").replace("xrange(", "range(")
                    .replace("from itertools import izip", "izip = zip"))
            lines.append(line)
        text = "\n".join(lines)
        if name == "levenshtein.py":
            marker = "        stat_correct += argmax_correct\n"
            assert text.count(marker) == 1, "unexpected m2scorer version"
            text = text.replace(marker, "        PER_SENTENCE.append((argmax_correct, argmax_proposed, argmax_gold))\n" + marker)
            text += "\nPER_SENTENCE = []\n"
        (DST / name).write_text(text, encoding="utf-8")


def _module():
    if "levenshtein" not in sys.modules:
        port()
        sys.path.insert(0, str(DST))
        spec = importlib.util.spec_from_file_location("levenshtein", DST / "levenshtein.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["levenshtein"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["levenshtein"]


def load_gold(path) -> tuple:
    """Same reading rules as m2scorer.load_annotation."""
    sources, gold = [], []
    for block in Path(path).read_text(encoding="utf-8").strip().split("\n\n"):
        lines = block.split("\n")
        source = lines[0][2:].strip()
        annotators: dict = {}
        for line in lines[1:]:
            fields = line[2:].split("|||")
            start, end = (int(x) for x in fields[0].split())
            if fields[1] == "noop":
                start = end = -1
            corrections = [c.strip() if c != "-NONE-" else "" for c in fields[2].split("||")]
            original = " ".join(source.split()[start:end])
            annotators.setdefault(int(fields[5]), []).append((start, end, original, corrections))
        n = len(source.split())
        edits = {a: [e for e in v if 0 <= e[0] <= n and 0 <= e[1] <= n] for a, v in annotators.items()}
        sources.append(source)
        gold.append(edits or {0: []})
    return sources, gold


def m2_counts(hyps: list, sources: list, gold: list) -> np.ndarray:
    """Per-sentence (tp, fp, fn)."""
    mod = _module()
    mod.PER_SENTENCE.clear()
    mod.batch_multi_pre_rec_f1(hyps, sources, gold, 2, 0.5, False, False, False)
    c = np.array(mod.PER_SENTENCE, dtype=float)
    return np.stack([c[:, 0], c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]], axis=1)
