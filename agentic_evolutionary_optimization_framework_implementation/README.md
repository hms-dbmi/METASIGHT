# METASIGHT agentic ensemble optimization

Implementation of the two-stage agentic ensemble optimization described in the manuscript Methods ("An Agentic
Evolutionary Framework for METASIGHT Ensemble Optimization").

- [`two_stage_impl/`](two_stage_impl/README.md): the two-stage search. Stage 1 is LLM-guided program evolution
  (OpenEvolve with GPT-6-luna); Stage 2 is model-guided refinement (Claude Opus 5.5) and selection. Its README covers
  installation, input data, running, budgets and tests.
- `selected_programs/`: the ensemble program finalized on the TCGA development cohort for each of the eight tasks:
  metastatic status (`M1`) and 1-, 2- and 3-year trajectory (`M2`, cutoffs 365, 730 and 1095 days), at patch and
  slide level. Each file is self-contained (numpy only): `get_ensemble_function()` returns
  `ensemble_blend(fm_probs, fm_names, cancer_types)`.
