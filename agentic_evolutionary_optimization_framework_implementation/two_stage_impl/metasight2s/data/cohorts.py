from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from metasight2s.data import cohort_builder as cb
from metasight2s.data.task_registry import get_task, list_tasks

N_FOLDS = 5
_CACHE: Dict[Tuple[str, Optional[int]], object] = {}


def tcga_match(task_id: str) -> str:
    t = get_task(task_id)
    if t.dataset == "TCGA":
        return task_id
    m = [x.task_id for x in list_tasks() if x.dataset == "TCGA" and x.model == t.model
         and x.level == t.level and x.cutoff == t.cutoff]
    assert len(m) == 1, (task_id, m)
    return m[0]


def is_tcga(task_id: str) -> bool:
    return get_task(task_id).dataset == "TCGA"


def split_name(hold: Optional[int]) -> str:
    return "full" if hold is None else f"h{hold}"


def parse_split(name: str) -> Optional[int]:
    if name == "full":
        return None
    if name.startswith("h") and name[1:].isdigit() and 0 <= int(name[1:]) < N_FOLDS:
        return int(name[1:])
    raise ValueError(f"split must be 'full' or h0..h{N_FOLDS - 1}, got {name!r}")


def splits_for(task_id: str) -> List[Optional[int]]:
    return list(range(N_FOLDS)) + [None] if is_tcga(task_id) else []


def build_cohort(task_id: str, hold: Optional[int] = None):
    key = (task_id, hold)
    if key in _CACHE:
        return _CACHE[key]
    task = get_task(task_id)
    if hold is not None and task.dataset != "TCGA":
        raise ValueError(f"{task_id}: only TCGA tasks have held-out folds")
    co = cb.build_task_cohort(task, hold)
    if hold is not None:
        full = build_cohort(task_id, None)
        fid = fold_ids(full)
        want = [i for i, f in zip(full.cohort_ids, fid) if int(f) != int(hold)]
        assert list(co.cohort_ids) == want, f"{task_id} h{hold}: kept rows differ from the full cohort's"
        assert list(co.fm_order) == list(full.fm_order), f"{task_id} h{hold}: FM order differs"
    _CACHE[key] = co
    return co


def fold_ids(co) -> np.ndarray:
    return (co.fold_map.drop_duplicates(co.id_col).set_index(co.id_col)["fold_id"]
            .reindex(co.cohort_ids).values.astype(int))
