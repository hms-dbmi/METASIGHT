from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict

from metasight2s.paths import PKG_ROOT

BUDGET_CSV = PKG_ROOT / "config" / "stage2_budget.csv"
BUDGET_COLUMNS = ("candidate_budget", "stage1_min_iterations", "stage1_max_iterations", "stage2_budget")
SPLITS = ("h0", "h1", "h2", "h3", "h4", "full")


def load_table(path: Path = BUDGET_CSV) -> Dict[str, dict]:
    with open(path, newline="") as f:
        table = {r["task_id"]: r for r in csv.DictReader(f)}
    for t, r in table.items():
        lo, hi, b2, k = (int(r[c]) for c in ("stage1_min_iterations", "stage1_max_iterations", "stage2_budget",
                                             "candidate_budget"))
        if not (0 < lo <= hi and hi + b2 == k):
            raise ValueError(f"{t}: budget row is inconsistent ({lo}, {hi}, {b2}, {k})")
    for t, r in table.items():
        T = tcga_task(t)
        if T not in table or any(r[c] != table[T][c] for c in BUDGET_COLUMNS):
            raise ValueError(f"{t}: its budget must equal that of {T}, whose full search gives its program")
    return table


def tcga_task(task_id: str) -> str:
    model, _cohort, rest = task_id.split("_", 2)
    return f"{model}_TCGA_{rest}"


def stage1_limits(task_id: str, split: str, table: Dict[str, dict] = None) -> dict:
    table = table if table is not None else load_table()
    if tcga_task(task_id) != task_id:
        raise ValueError(f"{task_id}: Stage 1 runs on TCGA tasks")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    row = table[task_id]
    serves = sorted(t for t in table if t != task_id and tcga_task(t) == task_id) if split == "full" else [task_id]
    return {"min_iterations": int(row["stage1_min_iterations"]), "max_iterations": int(row["stage1_max_iterations"]),
            "serves": serves}


def searches(task_id: str, table: Dict[str, dict] = None) -> list:
    table = table if table is not None else load_table()
    return list(SPLITS) if tcga_task(task_id) == task_id else []


def plan(task_id: str, n_carried: int, batch_size: int, table: Dict[str, dict] = None,
         override: int = None) -> dict:
    table = table if table is not None else load_table()
    if task_id not in table and override is None:
        raise KeyError(f"{task_id}: no Stage 2 budget in {BUDGET_CSV.name}")
    b2 = int(override) if override is not None else int(table[task_id]["stage2_budget"])
    carried = 2 * int(n_carried)
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if carried > b2:
        raise ValueError(f"{task_id}: {carried} carried slots exceed the Stage 2 budget {b2}")
    llm_slots = b2 - carried
    calls = math.ceil(llm_slots / batch_size) if llm_slots else 0
    base, extra = divmod(llm_slots, calls) if calls else (0, 0)
    per_call = [base + 1] * extra + [base] * (calls - extra)
    assert sum(per_call) == llm_slots and carried + llm_slots == b2
    row = table.get(task_id, {})
    return {"task_id": task_id, "stage2_budget": b2, "budget_source": "override" if override is not None else BUDGET_CSV.name,
            "carried_programs": int(n_carried), "carried_slots": carried, "llm_slots": llm_slots,
            "batch_size": int(batch_size), "llm_calls": calls, "proposals_per_call": per_call,
            "candidate_budget": int(row["candidate_budget"]) if row else None,
            "stage1_min_iterations": int(row["stage1_min_iterations"]) if row else None,
            "stage1_max_iterations": int(row["stage1_max_iterations"]) if row else None}
