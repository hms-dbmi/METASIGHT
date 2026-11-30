# METASIGHT two-stage ensemble search

METASIGHT combines the per-slide predictions of several pathology foundation models (FMs) into one prediction per
slide, with a separate ensemble program for each task. This package searches for those programs in two stages:

1. **Stage 1, LLM-guided program evolution.** OpenEvolve evolves a Python function
   `ensemble_blend(fm_probs, fm_names, cancer_types, context)`, starting from the coverage-aware mean of the FMs.
2. **Stage 2, model-guided refinement.** A language model proposes refinements of the best Stage 1 programs in a
   small recipe language; the code checks, fits and scores every proposal, within a fixed candidate budget.

The selected program is emitted as a self-contained numpy program that receives no labels.

Tasks: `M1_*` predicts metastatic status at diagnosis (M0 vs M1); `M2_*_cutoff<d>` predicts the clinical trajectory
at d days (stable, locoregional recurrence, distant metastasis). `patch` tasks combine CHIEF, GigaPath, KEEP and MUSK;
`slide` tasks combine CHIEF and GigaPath. TCGA is the training cohort; other cohorts are external.

## Locked evaluation

Every step that uses outcomes, Stage 1 evolution and Stage 2 fitting and selection, runs on TCGA training data only
(`metasight2s/data/cohorts.py`):

- **TCGA tasks** are cross-fitted over five folds. For held-out fold k, Stage 1 and Stage 2 run on the other four
  folds, and the reference ensembles, Caruana weights and per-cancer floors are computed on those four folds. The
  program they produce predicts fold k. The five held-out predictions together are the task's locked predictions.
- **External tasks** use the TCGA task with the same model, level and cutoff. Stage 1 and Stage 2 run once on that
  full TCGA cohort (the TCGA task's sixth search); the program is frozen and applied unchanged to every external
  cohort of that task, with no refitting and no recalibration. An external task has no search of its own. The hints a
  program may read (FM AUROCs, per-cancer floors and best FMs, reference ensemble AUROCs) come from its training
  cohort.

Each task's locked predictions are written to `locked_predictions.csv` and scored on the task's own cohort.

## Installation

Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Input data

The input folder layout is described in [DATA_FORMAT.md](DATA_FORMAT.md): a `tasks.csv`, and per task the FM
predictions (and, for TCGA tasks, the cohort with its folds). Set `METASIGHT2S_DATA` to the folder.

To try the package without data, write a synthetic folder:

```bash
.venv/bin/python examples/make_synthetic_data.py data/
```

It holds six tasks (three TCGA, three external) with random labels and FM probabilities; results on it have no
meaning.

## Running

```bash
.venv/bin/python -m metasight2s.pipeline plan all                                  # budget plan, no data needed
.venv/bin/python -m metasight2s.pipeline stage1-render M1_TCGA_slide --run run1      # Stage 1 inputs, all six splits
METASIGHT2S_ALLOW_API=1 .venv/bin/python -m metasight2s.pipeline stage1-run M1_TCGA_slide --run run1 --allow-api
.venv/bin/python -m metasight2s.pipeline stage1-export M1_TCGA_slide --run run1
METASIGHT2S_ALLOW_API=1 .venv/bin/python -m metasight2s.pipeline stage2 M1_TCGA_slide M1_HANCOCK_slide --run run1 \
    --allow-api
.venv/bin/python -m metasight2s.pipeline accounting --run run1
```

Stage 1 commands take TCGA tasks (an external task is mapped to its TCGA task); `--split h0..h4|full` limits them to
one split. `stage2` uses Claude Opus 5.5 by default (`config/stage2.yaml`); `--model` selects another Claude model,
`--provider openai` uses gpt-6-luna, and `--provider mock` runs offline with randomly drawn proposals (for testing
only; its output is not a search result). `--budget-override N` is for test runs only. Runs are written under
`runs/<run>/` (or `METASIGHT2S_RUNS`).

Offline run on the synthetic data, using the rendered initial programs as Stage 1 candidates:

```bash
export METASIGHT2S_DATA=data
.venv/bin/python -m metasight2s.pipeline stage1-render M1_TCGA_slide --run demo
mkdir -p demo_stage1 && cp runs/demo/stage1/M1_TCGA_slide/full/initial_program.py demo_stage1/M1_TCGA_slide.py
.venv/bin/python -m metasight2s.pipeline stage1-import M1_TCGA_slide --run demo --from demo_stage1
.venv/bin/python -m metasight2s.pipeline stage2 M1_TCGA_slide M1_HANCOCK_slide --run demo --provider mock \
    --budget-override 16
.venv/bin/python -m metasight2s.pipeline accounting --run demo
```

### API keys and the switch

Stage 1, the `openai` and `anthropic` Stage 2 providers and the connection test (`check-api`) call external APIs.
They run only when the command has `--allow-api` and the environment has `METASIGHT2S_ALLOW_API=1`; otherwise they
stop before any request.

- Stage 1 (OpenEvolve) and the `openai` provider read `OPENAI_API_KEY`.
- The `anthropic` provider reads `METASIGHT2S_ANTHROPIC_API_KEY`, or else the Anthropic SDK's own credentials
  (`ANTHROPIC_API_KEY`).
- Keys are never printed or written; each call's log keeps tokens, the model that answered, request id, latency and
  stop reason.

```bash
METASIGHT2S_ALLOW_API=1 .venv/bin/python -m metasight2s.pipeline check-api --run T1 --allow-api \
    --stage1 gpt-6-luna --anthropic claude-opus-5-5
```

## Stage 1

For each TCGA task and training split (h0 to h4: that fold held out; full: all folds), OpenEvolve evolves
`ensemble_blend` from `metasight2s/stage1/initial_program_M1.py` or `_M2.py`, with the settings of
`config/stage1_openevolve_template.yaml`: model gpt-6-luna, one model call per iteration, at least 100 and at most K - 20 iterations (Budget below),
early stopping from iteration 100 on once 30 iterations bring no gain of 0.0005 in `combined_score`, 5 islands, population 60.
`metasight2s/stage1/llm_compat.py` sends gpt-6 model names with reasoning-model parameters
(`max_completion_tokens`, no temperature), as OpenEvolve 0.4.0 does for gpt-5 names.

Fitness (`metasight2s/stage1/evaluator.py`) on the split's training cohort: the margins of the program over three
reference ensembles (the single best FM, ENSEMBLE_Sim the coverage-aware mean, ENSEMBLE_Val the Caruana-weighted
mean) on AUROC, across-fold AUROC standard deviation and Brier score, minus the per-cancer floor deficit (how far
the program falls below each cancer's best single-FM AUROC, for cancers with at least 30 samples).

Each part of a Stage 1 run (`metasight2s/stage1/run.py`) runs through OpenEvolve's controller, and its end state is
saved as a checkpoint at the database's last iteration when OpenEvolve has not saved one: OpenEvolve 0.4.0
checkpoints every 10 iterations and at the end only when the planned last iteration is a multiple of 10, also after
an early stop, so its own last checkpoint can miss up to 9 iterations. Every answered Stage 1 call is logged in
`runs/<run>/stage1/<task>/<split>/calls.jsonl` (model requested and served, request id, finish reason, prompt,
cached, completion and reasoning tokens, latency).

`stage1-export` reads the last checkpoint of a split, drops programs with evaluator errors, ranks the rest by strict
pass and `combined_score`, removes identical code, and keeps the top k (default 3) as that split's Stage 2 inputs;
for the accounting it records the Stage 1 calls and their tokens from the call log and the checkpoint's last
iteration. `stage1-import` copies existing programs in as Stage 1 candidates for offline tests; they are recorded as
not locked.

## Stage 2

One search runs on one training cohort. Its inputs are the split's top k Stage 1 programs with their Stage 1 scores
and source code, the training cohort's facts (outcome class counts, FM AUROCs and coverage, reference ensembles,
per-cancer floors), and the Stage 2 candidates scored so far (the 8 best and the previous round's).

Proposals are written in a recipe language (`metasight2s/stage2/grammar.py`): means, rank and weighted means, single
FMs and FM blends, logistic, polynomial and random-feature learners, the output of a Stage 1 program, mixes,
per-cancer routing (explicit or fitted), floor protection, and calibration (none, global, per cancer). The model
chooses structure and hyperparameters; the code fits every coefficient on the training cohort with fixed seeds, so
each proposal maps to one label-free SPEC. Limits per proposal: depth 6, 40 nodes, 8 fitted nodes.

Each round is one model call with three parts: the system prompt (the same for all tasks), the task block (fixed for
a search) and the progress block (the 8 best candidates with their margins and the cancers under their floor, the
previous round's results, recent failures, slots left). The reply is JSON with exactly the requested number of
proposals.

Candidates are scored on the training cohort and ranked by strict pass, then zero floor deficit, then the smallest
of the three margins, then their sum, the same rule for every task. The best candidate over the whole budget is
emitted as a self-contained program (interpreter, SPEC and, if used, the Stage 1 source) and checked to reproduce the
search's blend; only a program that passes this check is applied, unchanged, to the held-out fold or the external
cohorts. A search whose Stage 1 run returned fewer than k programs is not run.

## Budget

- Each TCGA task has a candidate budget K per search (`candidate_budget` in `config/stage2_budget.csv`): 291 for
  metastasis status (M1), 285 for trajectory (M2). All six searches of a task have this budget. The row of an
  external task repeats the values of its TCGA task.
- Stage 1: at least 100 iterations, one model call each, and at most K - 20 (`stage1_min_iterations`,
  `stage1_max_iterations`): 100 to 271 for M1, 100 to 265 for M2, the same for all six runs of a task. The first 69
  iterations run with early stopping off; the run then resumes from that state with early stopping on (30 iterations
  without a gain of 0.0005 in `combined_score` over the best program scored since the resume) up to the maximum, so a
  run makes at least 100 iterations and can end at iteration 100. Six runs per TCGA task (one per held-out fold and
  one on the full cohort), 48 in all: 4,800 to 12,792 Stage 1 calls.
- Stage 2: B2 = 20 slots per search (`stage2_budget`), so Stage 1 plus Stage 2 never exceeds K. A TCGA task runs six
  searches: one per held-out fold, and one on the full TCGA cohort, whose program serves every external cohort of the
  task. An external task runs none.
- Every slot counts once, whether its candidate is scored, fails a check, repeats an earlier proposal or was not
  returned. A search always uses exactly B2 slots; there is no early stopping.
- Slots 1 to 2k: the k Stage 1 programs, raw and with a global calibration.
- The remaining B2 - 2k slots are model proposals, at most 8 per call, spread evenly over ceil((B2 - 2k) / 8) calls.
  With k = 3: 14 proposals in 2 calls of 7 per search; 48 searches over the 8 TCGA tasks, 96 Stage 2 calls
  (`python -m metasight2s.pipeline plan all`).
- Seed: `stage1-render`, `stage1-run` and `stage2` take `--seed` (default 0). It is OpenEvolve's `random_seed` in
  Stage 1 and the seed of the random-feature projections in Stage 2, and it is recorded with every run and search. A
  run folder holds one seed; repeat the pipeline under another `--run` name for another seed (for example seeds 0 to
  4, seed 0 being the primary run).
- Transport retries after an API error are not counted as calls; in both stages each call's log keeps tokens, the
  model that answered, request id, latency and stop reason.

## Outputs

Per task, `runs/<run>/stage2/<task>/`:

- `searches/<split>/`: `budget.json`, `ledger.jsonl` (one row per slot), `calls.jsonl` (one row per model call),
  `prompts/` (system prompt, task block, every round and every reply), `program.py` (the selected program),
  `selected.json`, `verify.json` (the program reproduces the search's blend), `summary.json`;
- `locked_predictions.csv` (one row per sample: id, cancer type, fold or cohort, label, prediction) and
  `summary.json` with the locked metrics.

Per Stage 1 run, `runs/<run>/stage1/<TCGA task>/<split>/`: the rendered `config.yaml`, `calls.jsonl`,
`stage1_schedule.json` (its parts, calls per part, last checkpoint) and `openevolve_output/`; the export writes
`runs/<run>/stage1_candidates/`.

`accounting` writes `runs/<run>/accounting.csv`: per task, the searches, Stage 1 source, calls, iterations and
tokens, Stage 2 slots by status, model calls and tokens.

## Tests

Offline; no API call is made.

```bash
.venv/bin/python tests/test_guards.py              # API switch, write guard, budget plan, export, providers
.venv/bin/python tests/test_pipeline_synthetic.py  # end to end on synthetic data with the offline mock
```

## Layout

```
config/            OpenEvolve template, Stage 2 settings, Stage 2 budget per task
metasight2s/
  data/            input loading, cohorts and folds, reference ensembles, metrics
  stage1/          OpenEvolve inputs, evaluator, run, export
  stage2/          recipe language, fitting, interpreter, prompts, model providers, search, scoring, emitted program
  pipeline.py      command line
  check_api.py     connection test
examples/          synthetic data generator
tests/             offline tests
```

## License

This project is licensed under the GNU Affero General Public License v3.0; see [LICENSE](LICENSE).
`metasight2s/stage1/llm_compat.py` adapts code from OpenEvolve 0.4.0 (Apache License 2.0); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
