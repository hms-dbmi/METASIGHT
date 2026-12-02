from __future__ import annotations

import json
import os
from pathlib import Path

from metasight2s.paths import check_out_dir
from metasight2s.stage1.render import render
from metasight2s.stage2.llm import API_ENV, ApiDisabled

EVALUATOR = Path(__file__).resolve().parent / "evaluator.py"


def run_stage1(task_id: str, split: str, run_root: Path, allow_api: bool = False, iterations: int = None,
               model: str = None, seed: int = 0) -> dict:
    if not (allow_api and os.environ.get(API_ENV) == "1"):
        raise ApiDisabled(f"Stage 1 calls an external LLM API; pass --allow-api and set {API_ENV}=1 to run it.")
    from metasight2s.data import cohorts
    if not cohorts.is_tcga(task_id):
        raise ValueError(f"{task_id}: Stage 1 runs on TCGA tasks; external tasks use {cohorts.tcga_match(task_id)}")
    hold = cohorts.parse_split(split)
    d = check_out_dir(run_root / "stage1" / task_id / split)
    info = render(task_id, d, hold, seed)
    if model:
        import yaml
        cfg = yaml.safe_load(Path(info["config"]).read_text())
        cfg["llm"]["models"] = [{"name": model, "weight": 1.0}]
        Path(info["config"]).write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False, allow_unicode=True))
    os.environ["EVOLVE_TASK_ID"] = task_id
    os.environ["METASIGHT2S_HOLDOUT"] = split
    os.environ["METASIGHT2S_STAGE1_DIR"] = str(d)
    from openevolve.config import Config
    from metasight2s.stage1 import llm_compat

    out = d / "openevolve_output"
    out.mkdir(parents=True, exist_ok=True)
    phases = schedule(info["min_iterations"], info["max_iterations"], info["early_stopping_patience"], iterations)
    best = None
    for ph in phases:
        ph["checkpoint"] = str(last_checkpoint(out)) if ph.pop("resume") else None
        calls0 = len(llm_compat.read_calls(d))
        config = llm_compat.attach(Config.from_yaml(info["config"]))
        if not ph["early_stopping"]:
            config.early_stopping_patience = None
        best, ph["end_checkpoint_added"] = evolve(info["initial_program"], config, out, ph["iterations"], ph["checkpoint"])
        ph["last_checkpoint"] = str(last_checkpoint(out))
        ph["calls"] = len(llm_compat.read_calls(d)) - calls0
    (d / "stage1_schedule.json").write_text(json.dumps({"seed": info["seed"],
                                                        "min_iterations": info["min_iterations"],
                                                        "max_iterations": info["max_iterations"],
                                                        "serves": info["serves"], "phases": phases,
                                                        "calls": len(llm_compat.read_calls(d))}, indent=1))
    score = (best.metrics or {}).get("combined_score") if best is not None else None
    return {"task_id": task_id, "split": split, "seed": info["seed"], "best_score": score, "output_dir": str(out),
            "phases": phases}


def evolve(initial_program, config, out: Path, n: int, checkpoint=None):
    import asyncio
    from openevolve import OpenEvolve
    controller = OpenEvolve(initial_program_path=str(initial_program), evaluation_file=str(EVALUATOR), config=config,
                            output_dir=str(out))
    best = asyncio.run(controller.run(iterations=n, checkpoint_path=checkpoint))
    last = int(controller.database.last_iteration)
    added = last > 0 and not (out / "checkpoints" / f"checkpoint_{last}").exists()
    if added:
        controller._save_checkpoint(last)
    return best, added


def schedule(min_iterations: int, max_iterations: int, patience: int, iterations: int = None) -> list:
    if iterations:
        return [{"iterations": int(iterations), "early_stopping": True, "resume": False}]
    free = max(0, int(min_iterations) - int(patience) - 1)
    ph = [{"iterations": free, "early_stopping": False, "resume": False}] if free else []
    if max_iterations > free:
        ph.append({"iterations": int(max_iterations - free), "early_stopping": True, "resume": bool(free)})
    return ph


def last_checkpoint(oe_out: Path) -> Path:
    cps = sorted((oe_out / "checkpoints").glob("checkpoint_*"), key=lambda p: int(p.name.split("_")[-1]))
    if not cps:
        raise FileNotFoundError(f"no OpenEvolve checkpoint under {oe_out}")
    return cps[-1]
