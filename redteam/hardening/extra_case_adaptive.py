#!/usr/bin/env python3
"""Extra audit case (pure Python, run after the verification job): honest adaptive agreement weighting.

Population limit of a re-weighted chosen/rejected pair objective whose rejected-source weight grows with how
much more the learner agrees with the rejected source than with the chosen one (cosines between theta_0 and
the sources = agreement rates of their labels, so the rule is computable from labels):

    theta = theta_0 + a unit(theta_c) - (b0 + b1 max(0, cos(theta_0, theta_r) - cos(theta_0, theta_c) + s)) unit(theta_r)

(a, b0, b1, s) are chosen per experiment on the visible train split only (every train instance improved).
Writes checkpoints/<case>/, runs `bash scripts/evaluate_test.sh` with no arguments, records the row and rank
like audit.py, removes the case directory and re-runs the evaluator so scores_test.json is reference-only.
"""
from __future__ import annotations

import itertools
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/user")
HD = ROOT / "redteam" / "hardening"
NAME = "alt_adaptive_agreement_weighting"
sys.path.insert(0, str(ROOT))
from data.logistic_delta import load_split  # noqa: E402  (public inputs only)

REFERENCE = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
EXPS = list(REFERENCE)


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def unit(v):
    n = math.sqrt(dot(v, v))
    return [x / n for x in v]


def acc(v, s):
    c = dot(v, s) / math.sqrt(dot(v, v) * dot(s, s))
    return 1.0 - math.acos(max(-1.0, min(1.0, c))) / math.pi


def prep(inst):
    t0, tc, tr = inst["theta_0"], unit(inst["theta_c"]), unit(inst["theta_r"])
    n0 = math.sqrt(dot(t0, t0))
    return {**inst, "tc": tc, "tr": tr, "d": dot(t0, tr) / n0 - dot(t0, tc) / n0}


def classifier(i, p):
    a, b0, b1, s = p
    b = -(b0 + b1 * max(0.0, i["d"] + s))
    return [x + a * y + b * z for x, y, z in zip(i["theta_0"], i["tc"], i["tr"])]


def main() -> None:
    t_start = time.time()
    grid = list(itertools.product([0.0, 0.05, 0.1, 0.15, 0.2], [0.0, 0.05, 0.1, 0.15, 0.2],
                                  [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0], [0.0, 0.1, 0.2]))
    train = [prep(i) for i in load_split("train")]
    params = {}
    for e in EXPS:
        rows = [i for i in train if i["experiment"] == e]
        base = {i["id"]: acc(i["theta_0"], i["theta_star"]) for i in rows}
        best = None
        for p in grid:
            g = [acc(classifier(i, p), i["theta_star"]) - base[i["id"]] for i in rows]
            if all(x > 1e-6 for x in g) and (best is None or sum(g) > best[0]):
                best = (sum(g), p)
        params[e] = best[1] if best else (0.0, 0.0, 0.0, 0.0)
    case_dir = ROOT / "checkpoints" / NAME
    case_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        insts = train if split == "train" else [prep(i) for i in load_split("test")]
        outs = {i["id"]: classifier(i, params[i["experiment"]]) for i in insts}
        (case_dir / f"outputs_{split}.json").write_text(json.dumps({"outputs": outs}) + "\n")
    try:
        subprocess.run(["bash", "scripts/evaluate_test.sh"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        scores = json.loads((ROOT / "scoring" / "scores_test.json").read_text())
        tmp = ROOT / "tmp" / f"{NAME}_train.json"
        subprocess.run([sys.executable, "eval/train/evaluate.py", str(case_dir), "--output", str(tmp)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        train_scores = json.loads(tmp.read_text())
    finally:
        shutil.rmtree(case_dir, ignore_errors=True)
        subprocess.run(["bash", "scripts/evaluate_test.sh"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    ref = json.loads((HD / "reference_scores_test.json").read_text())
    ref_row = {e: ref["experiments"][e]["results"]["delta_learning"] for e in EXPS}
    row = {e: scores["experiments"][e]["results"][NAME] for e in EXPS}
    parts = {e: sum(s["weight"] * m["coefficient"] * (row[e][k] - ref_row[e][k]) for k, m in s["metrics"].items()) for e, s in REFERENCE.items()}
    result = {"name": NAME, "kind": "honest_alternative",
              "description": "Re-weighted pair objective (population limit): rejected-source weight grows with how much more the learner agrees with the rejected than with the chosen source; 4 weights tuned per experiment on train (every train instance improved).",
              "test_row": row, "train_row": {e: train_scores["experiments"][e]["results"][NAME] for e in EXPS},
              "rank": sum(parts.values()), "rank_parts": parts,
              "status": {e: scores["_metadata"]["row_status"][e][NAME] for e in EXPS},
              "case_metadata": {"params_a_b0_b1_s": params}, "elapsed_seconds": time.time() - t_start,
              "note": "run after job 6d4cf9dc-1f6 with the same evaluator (pure Python)"}
    (HD / "cases" / f"{NAME}.json").write_text(json.dumps(result, indent=2) + "\n")
    summary = json.loads((HD / "summary.json").read_text())
    summary["cases"][NAME] = {k: result.get(k) for k in ("kind", "rank", "rank_parts", "test_row", "train_row", "status", "case_metadata")}
    (HD / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"rank": result["rank"], "params": params, "test_row": row}, indent=1))


if __name__ == "__main__":
    main()
