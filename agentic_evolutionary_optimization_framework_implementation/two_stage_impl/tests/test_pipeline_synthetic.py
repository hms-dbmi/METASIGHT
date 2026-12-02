from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "examples"))
warnings.filterwarnings("ignore")
TMP = Path(tempfile.mkdtemp(prefix="m2s_synthetic_"))
os.environ["METASIGHT2S_DATA"] = str(TMP / "data")
os.environ["METASIGHT2S_RUNS"] = str(TMP / "runs")
os.environ.pop("METASIGHT2S_ALLOW_API", None)

import make_synthetic_data

make_synthetic_data.main(TMP / "data", seed=0)

from metasight2s import pipeline
from metasight2s.data import cohorts as C

PAIRS = [("M1_TCGA_slide", "M1_HANCOCK_slide"), ("M2_TCGA_slide_cutoff365", "M2_DFCI_slide_cutoff365")]
ALL = [t for t, *_ in make_synthetic_data.TASKS]
BUDGET = 16
RUN = "synthetic"


def test_cohorts():
    for t in ALL:
        co = C.build_cohort(t)
        assert co.viable and len(co.y) > 0, (t, co.reason)
        assert set(co.baselines) == {"single_best", "ENSEMBLE_Sim", "ENSEMBLE_Val"}
        assert co.per_cancer_floor and co.tcga is not None
    for t in ALL:
        if not C.is_tcga(t):
            continue
        fid = C.fold_ids(C.build_cohort(t))
        for k in range(C.N_FOLDS):
            co = C.build_cohort(t, k)
            assert len(co.y) == int((fid != k).sum())


def test_stage1_evaluator():
    from metasight2s.stage1 import evaluator
    prog = str(PKG / "metasight2s" / "stage1" / "initial_program_M1.py")
    os.environ["METASIGHT2S_STAGE1_DIR"] = str(TMP / "stage1_eval")
    os.environ["METASIGHT2S_HOLDOUT"] = "h1"
    try:
        os.environ["EVOLVE_TASK_ID"] = "M1_TCGA_slide"
        r = evaluator.evaluate(prog)
        assert "error" not in r and np.isfinite(r["combined_score"]), r
        os.environ["EVOLVE_TASK_ID"] = "M1_HANCOCK_slide"
        r = evaluator.evaluate(prog)
        assert "TCGA training cohorts only" in r.get("error", ""), r
    finally:
        for k in ("METASIGHT2S_STAGE1_DIR", "METASIGHT2S_HOLDOUT", "EVOLVE_TASK_ID"):
            os.environ.pop(k, None)


def test_stage1_render():
    for T, _ in PAIRS:
        pipeline.main(["stage1-render", T, "--run", RUN])
        for split in pipeline.SPLITS:
            d = TMP / "runs" / RUN / "stage1" / T / split
            src = (d / "initial_program.py").read_text()
            compile(src, str(d / "initial_program.py"), "exec")
            assert "{{TASK_CONTEXT}}" not in src and (d / "config.yaml").exists()


def test_stage2_mock():
    src = TMP / "stage1_programs"
    src.mkdir(exist_ok=True)
    for T, E in PAIRS:
        shutil.copyfile(TMP / "runs" / RUN / "stage1" / T / "full" / "initial_program.py", src / f"{T}.py")
        pipeline.main(["stage1-import", T, "--run", RUN, "--from", str(src)])
        pipeline.main(["stage2", T, E, "--run", RUN, "--provider", "mock", "--budget-override", str(BUDGET)])
        for t in (T, E):
            out = TMP / "runs" / RUN / "stage2" / t
            s = json.loads((out / "summary.json").read_text())
            assert s["status"] == "done", s["status"]
            assert s["searches"] == (C.N_FOLDS + 1 if t == T else 0)
            assert s["stage1_locked"] is False
            assert s["seed"] == 0
            for p in s["per_search"]:
                assert p["slots_used"] == BUDGET and p["seed"] == 0
                assert p["verify"]["parity_max_abs_diff"] == 0.0 and p["verify"]["parity_nan_pattern_equal"]
            if t == E:
                full = TMP / "runs" / RUN / "stage2" / T / "searches" / "full"
                assert s["frozen_program"]["search"] == f"{T}/full" and s["frozen_program"]["status"] == "done"
                assert Path(s["frozen_program"]["program"]) == full / "program.py" and not (out / "searches").exists()
                assert s["llm_calls"] == 0 and s["slots_used"] == 0
            co = C.build_cohort(t)
            with open(out / "locked_predictions.csv") as f:
                rows = list(csv.DictReader(f))
            assert [r[co.id_col] for r in rows] == [str(i) for i in co.cohort_ids]
            pcols = [c for c in rows[0] if c.startswith("pred")]
            vals = np.array([[float(r[c]) for c in pcols] for r in rows])
            assert np.isfinite(vals).all()
            if t == T:
                assert [int(r["fold"]) for r in rows] == list(C.fold_ids(co))


def test_full_search_shared():
    T, E = PAIRS[0]
    full = TMP / "runs" / RUN / "stage2" / T / "searches" / "full"
    before = (full / "program.py").read_bytes(), (full / "ledger.jsonl").stat().st_mtime_ns
    pipeline.main(["stage2", E, "--run", RUN, "--provider", "mock", "--budget-override", str(BUDGET)])
    assert ((full / "program.py").read_bytes(), (full / "ledger.jsonl").stat().st_mtime_ns) == before
    try:
        pipeline.main(["stage2", E, "--run", RUN, "--provider", "mock", "--budget-override", str(BUDGET), "--seed", "1"])
        raise AssertionError("a second seed was accepted in the same run folder")
    except SystemExit as e:
        assert "--seed" in str(e)


def test_seed_and_context():
    import yaml
    T = PAIRS[0][0]
    pipeline.main(["stage1-render", T, "--run", RUN + "_s3", "--split", "h0", "--seed", "3"])
    d = TMP / "runs" / (RUN + "_s3") / "stage1" / T / "h0"
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    assert cfg["random_seed"] == 3 and cfg["database"]["random_seed"] == 3
    text = cfg["prompt"]["system_message"]
    assert "Outcome classes (samples):" in text and "FM coverage (samples with a prediction):" in text
    assert "single best FM:" in text


def test_verification_enforced():
    from metasight2s.stage2 import refine
    from metasight2s.stage2.llm import make_model
    import yaml
    T = PAIRS[0][0]
    cfg = yaml.safe_load((PKG / "config" / "stage2.yaml").read_text())
    cfg["provider"], cfg["seed"] = "mock", 0
    real = refine._parity
    refine._parity = lambda *a, **k: {"parity_max_abs_diff": 1.0, "parity_nan_pattern_equal": True}
    try:
        root = TMP / "runs" / (RUN + "_bad")
        shutil.copytree(TMP / "runs" / RUN / "stage1_candidates", root / "stage1_candidates")
        res = refine.split_search(T, 0, root, cfg, make_model(cfg), budget_override=BUDGET, log=lambda *_: None)
        assert res["status"].startswith("failed"), res["status"]
    finally:
        refine._parity = real


def test_accounting():
    pipeline.main(["accounting", "--run", RUN])
    with open(TMP / "runs" / RUN / "accounting.csv") as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["task_id"] for r in rows) == sorted(t for pair in PAIRS for t in pair)


if __name__ == "__main__":
    try:
        for name, fn in list(globals().items()):
            if name.startswith("test_"):
                fn(); print(f"PASS {name}")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
