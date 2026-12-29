---
title: English Tutor
sdk: docker
app_port: 7860
---

# Consensus-Based N-best Edit Voting for Precision-Oriented Grammatical Error Correction in Learner Chat

A bilingual (Vietnamese–English) chat tutor. It extracts the English words from a
code-mixed message, corrects them with `grammarly/coedit-large`, keeps only the ERRANT
edits supported by enough of the N-best beams, and replies with `google/flan-t5-large`.

```
U ──> Stage 1: word-level LID (diacritics + phonotactics + wordfreq + HMM) ──> U_EN
      Stage 2A: coedit-large (N beams) ─> ERRANT edits ─> voting ─> Y_GEC, A
      Stage 2B: context buffer (BM25 + recency + importance) + U ─> flan-t5-large ─> Y_chat
      Stage 3 : wait for both branches, return (Y_GEC, A, Y_chat)
```

## Project structure

Run `main.py`, `app.py` and `trial_cases.py` directly; the rest is grouped by purpose.

| Path | Contents |
|---|---|
| `main.py` | Console tutor, or the web page with `--web`; starts in `bilingual` mode |
| `app.py` | FastAPI server |
| `trial_cases.py` | End-to-end cases with the real models (`trial_cases.py thi ten --no-chat` runs some groups only) |
| **`tutor/`** | **The system** |
| `tutor/pipeline.py` | The three stages, context buffer, model loading |
| `tutor/lid_module.py` | Word-level language identification |
| `tutor/bilingual.py` | Whole utterance in English with the learner's words kept (`DIALOGUE_MODE=bilingual`) |
| `tutor/claude_rewriter.py` | The same by the Claude API (`BILINGUAL_ENGINE=claude`): one call, names checked |
| `tutor/meaning.py` | Refuses translations and edits that change what the learner said |
| `tutor/names.py` | Finds Vietnamese names and protects them from translation and correction |
| `tutor/cases.py` | Clear spelling, agreement and tense errors; usage notes; check that replies invent nothing |
| `tutor/explain.py` | Vietnamese explanation for each correction, from its ERRANT error type |
| `tutor/session_store.py` | Conversation history in SQLite |
| `tutor/index.html` | Web page |
| **`experiments/`** | **The paper's experiments**, run as `python -m experiments.<name>` |
| `experiments/evaluate.py` | GEC evaluation (ERRANT P/R/F0.5, GLEU) |
| `experiments/paper_experiments.py` | Tables, figures, latency and N sweep for the paper |
| `experiments/run_experiments.py` | Metrics with CI, K ablation, BEA-2019 grid, sample conversations -> `results/experiment/` |
| `experiments/pick_examples.py` | Selects qualitative examples |
| `experiments/m2.py` | M² scoring helper |
| `tests/` | Unit tests (no model download needed) |
| `results/` | Paper tables and figures |
| `Dockerfile` | Container for Hugging Face Spaces (port 7860) |

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The first run downloads both models (about 3 GB each). On a 4 GB GPU (RTX 3050) both fit
in bfloat16. Set `CHAT_DEVICE=cpu` if the GPU runs out of memory, or
`GEC_DEVICE=cpu CHAT_DEVICE=cpu` without a GPU (about 8 GB RAM, slower).

## Unit tests

```bash
.venv/bin/pytest
```

## Web demo

```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. There is no authentication.

| Variable | Default | Meaning |
|---|---|---|
| `DIALOGUE_MODE` | `paper` | `paper`: FLAN-T5 reads the raw message. `bilingual`: whole-sentence tutoring, see below; also loads `Helsinki-NLP/opus-mt-vi-en` (about 290 MB) |
| `BILINGUAL_ENGINE` | `local` | Bilingual mode only. `claude`: the Claude API writes the English sentence; messages are sent to Anthropic and billed. `local`: nothing leaves the computer |
| `CLAUDE_MODEL` | `claude-haiku-5-5` | Model for `BILINGUAL_ENGINE=claude` |
| `EDIT_MODE` | `voting` | `voting` or `filtering` (Algorithm 1) |
| `SESSION_DB` | `sessions.db` | SQLite file with the conversation history, in plain text; must be on a local disk. Sessions unused for 30 days are deleted at start-up |
| `MT_DEVICE` | `cpu` | Device of the translation model |

History survives a restart and `--workers N` is supported, but every worker loads its own
copy of the models.

API: `POST /api/chat` `{message, session_id?}`, `DELETE /api/session/{id}`, `GET /api/health`.

With Docker:

```bash
docker build -t english-tutor .
docker run -p 7860:7860 english-tutor
```

### Whole-sentence tutoring (`DIALOGUE_MODE=bilingual`)

This mode is not the system of the paper; `paper` mode and the experiments do not use it.

With `BILINGUAL_ENGINE=claude`, Claude writes the English sentence, lists the learner's mistakes and
explains them in Vietnamese. People's names must come back exactly as typed, otherwise it is asked
once more. Without network, credit or a valid key the local steps below are used and the page says
so. FLAN-T5 still writes the reply. Credentials: `ant auth login   # or set ANTHROPIC_API_KEY, ant
CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`.

The steps of the `local` engine:

1. `tooday, tôi ate bữa sáng` -> `tooday, I ate breakfast`: the whole message is
   translated, written as a sentence (capital, full stop) because the translator answers bare
   lower-case text with software menu strings, and the learner's own English forms are put back. A translation that loses a content
   word, a person or a negation is refused; if all are, only the Vietnamese pieces are translated.
   In the piecewise case a classifier before an English noun becomes an article (`cái project` ->
   `the project`).
   Vietnamese names, places and dishes are swapped for names the models copy (`Hoa` -> `Mary`)
   and put back afterwards: people as typed (`Đức`), places in English spelling (`Da Nang`). So `Đức` is not read as "Germany".
2. Clear errors are repaired before the beam search: non-words, the verb form after an auxiliary
   (`didn't finished`), subject-verb agreement with a
   pronoun, and tense against a time expression (`yesterday`, `tomorrow`, or Vietnamese `đã`).
   Candidates that still contain one, or that add a "will" nothing in the sentence asks for,
   lose 0.5 in score. Edits that add or
   drop a content word or a negation are discarded. The vote is otherwise Algorithm 1.
3. If both tenses are correct (`today, I ate / I eat`), the learner's form stays and a note
   explains the difference.
4. FLAN-T5 answers the corrected sentence, after the correction instead of in parallel. A reply
   that names a noun nobody mentioned, asks for what was just said or claims an acquaintance
   (`Huong is a friend of mine`) is replaced by the next beam or by a neutral question.

On the 500 BEA-2019 development sentences, step 2 changes ERRANT F0.5 from 43.88 to 45.61.
The rules were adjusted on these same sentences.

## Reproducing the paper experiments

Corpora and the M² scorer are **not** included in this repository. Obtain them under their
own licences: [JFLEG](https://github.com/keisks/jfleg) (CC BY-NC-SA 4.0) and CoNLL-2014
(research use only).

```bash
git clone --depth 1 https://github.com/keisks/jfleg data/jfleg
git clone --depth 1 https://github.com/nusnlp/m2scorer third_party/m2scorer
export CUDA_VISIBLE_DEVICES=          # paper runs use CPU, seed 42
.venv/bin/python -m experiments.paper_experiments import     # prepare inputs (see note below)
.venv/bin/python -m experiments.paper_experiments check
.venv/bin/python -m experiments.paper_experiments table2     # table2_summary.{csv,md}
.venv/bin/python -m experiments.paper_experiments figure     # fig_grouped_metrics.png
.venv/bin/python -m experiments.paper_experiments latency
.venv/bin/python -m experiments.paper_experiments generate --N 2 8 12   # slow, resumable
.venv/bin/python -m experiments.paper_experiments sweep
.venv/bin/python -m experiments.pick_examples                # qualitative_candidates.md
```

`import` reads the authors' N=4 beam outputs and data files (`--team PATH`), which are not
distributed here. Without them, `table2` and later steps will not run as-is; the
published outputs are in `results/`.

JSON and CSV export of everything (after `import`), see `python -m experiments.run_experiments --help`:

```bash
.venv/bin/python -m experiments.paper_experiments generate --N 1 2     # beams for the K ablation, slow
.venv/bin/python -m experiments.run_experiments latency                # keep the machine idle
.venv/bin/python -m experiments.run_experiments conversations
.venv/bin/python -m experiments.run_experiments metrics
.venv/bin/python -m experiments.run_experiments ablation
.venv/bin/python -m experiments.run_experiments report
```

`python -m experiments.run_experiments tune` (optional) needs
[W&I+LOCNESS v2.1](https://www.cl.cam.ac.uk/research/nl/bea2019st/) unpacked in `data/bea19/`.

Every table and figure of the Results section from fresh GPU output (float16; fetches missing corpora
and the M² scorer; needs `pip install matplotlib`; `--limit 10` is a smoke test):

```bash
.venv/bin/python -m experiments.export_eval_outputs --output-dir eval_outputs
```

Standalone JFLEG evaluation, which only needs the clone above:

```bash
.venv/bin/python -m experiments.evaluate --num-beams 2 4 8
```

## Known limitations

- In `paper` mode FLAN-T5 reads Vietnamese poorly (many characters are out of vocabulary), so
  replies rely mostly on the English part and can be short or off-topic.
- In `paper` mode GEC only sees the extracted English words. Inserted articles and first-letter case changes
  are discarded where Vietnamese was cut out, which also discards the few that were right
  (`đến london` is not capitalised).
- Names are found by capital letters, titles (`chị hồng`), context and word lists. In lower case a
  name that is also a word (`với hoa`, `với sơn`) or a rare name can still be translated.
- In `bilingual` mode the translation model is small: on 30 new hand-written code-mixed sentences
  24 outputs matched a reference. The wrong ones can still change the meaning; the grammar card shows the English draft, and marks edits that only fix our translation.
- Sentences whose output exceeds 128 tokens are left unchanged, with a warning.
