from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from metasightcmp import units as U
from metasightcmp.data import cohort_builder as cb


def prob_cols(model: str):
    return ["pred_prob_metastasis"] if model == "Model_1" else ["pred_prob_class0", "pred_prob_class1",
                                                                "pred_prob_class2"]


def file_name(task_id: str, method: str, seed: Optional[int] = None) -> str:
    return f"{task_id}__{method}.csv" if seed is None else f"{task_id}__{method}__s{seed}.csv"


def slide_table(co, rows: np.ndarray) -> pd.DataFrame:
    return cb._df_from_blend(rows, co)


def patient_table(co, patient_pred: np.ndarray) -> pd.DataFrame:
    ids, y, cancers, folds, n_rows = U.patient_labels(co)
    id_name = "patient_id" if U.has_patients(co) else (co.id_col if co.id_col != "row_id" else "slide_id")
    out = pd.DataFrame({id_name: ids, "cancer_type": cancers, "true_label": y})
    if folds is not None and U.has_patients(co):
        out["fold_id"] = folds
    out["n_slides"] = n_rows
    v = np.asarray(patient_pred, float).reshape(len(ids), -1)
    for i, c in enumerate(prob_cols(co.model)):
        out[c] = v[:, i]
    return out


def write(out_dir: Path, co, method: str, seed: Optional[int], rows: Optional[np.ndarray] = None,
          patients: Optional[np.ndarray] = None) -> Path:
    out_dir = Path(out_dir)
    name = file_name(co.task_id, method, seed)
    if rows is not None:
        (out_dir / "predictions" / "slide_level").mkdir(parents=True, exist_ok=True)
        slide_table(co, rows).to_csv(out_dir / "predictions" / "slide_level" / name, index=False)
        patients = U.to_patients(co, rows)
    (out_dir / "predictions" / "patient_level").mkdir(parents=True, exist_ok=True)
    f = out_dir / "predictions" / "patient_level" / name
    patient_table(co, patients).to_csv(f, index=False)
    return f
