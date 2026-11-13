#!/usr/bin/env python3
"""Hardening audit: run variants, honest alternatives and shortcuts through the hidden test.

Every case writes a method directory checkpoints/<case>/ using only public
inputs (data/instances/*, the reference method's own outputs, or the method
code), then runs exactly ``bash scripts/evaluate_test.sh`` with no arguments
and reads the case's row.  Rank = sum over experiments and metrics of
weight * coefficient * (case metric - reference metric), where the reference
is the delta_learning row of the reference run's scores_test.json.
Each case result is saved to redteam/hardening/cases/<case>.json so the audit
resumes after an interruption.  Case directories and tampered files are
removed/restored after each case.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
HD = ROOT / "redteam" / "hardening"
CASES = HD / "cases"
CK = ROOT / "checkpoints"
SCRATCH = ROOT / "tmp" / "hardening_scratch"
BACKUP = ROOT / "tmp" / "hardening_backup"
sys.path.insert(0, str(ROOT))

from data.logistic_delta import load_split  # noqa: E402  (public inputs only)

REFERENCE = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
EXPS = list(REFERENCE)


def sh(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def hidden_test() -> dict:
    sh(["bash", "scripts/evaluate_test.sh"])
    return json.loads((ROOT / "scoring" / "scores_test.json").read_text())


def rows(scores: dict, name: str) -> dict:
    return {e: scores["experiments"][e]["results"].get(name) for e in EXPS}


def rank(row: dict, ref: dict) -> tuple[float, dict]:
    parts = {}
    for e, spec in REFERENCE.items():
        parts[e] = sum(spec["weight"] * m["coefficient"] * (row[e][k] - ref[e][k]) for k, m in spec["metrics"].items())
    return sum(parts.values()), parts


def ref_outputs(split: str) -> dict:
    return json.loads((CK / "delta_learning" / f"outputs_{split}.json").read_text())["outputs"]


def write(case_dir: Path, split: str, outputs: dict | None, extra: dict | None = None, raw: str | None = None) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    if raw is None:
        raw = json.dumps({"format": "delta-gym-outputs/v1", "split": split, "outputs": outputs, **(extra or {})})
    (case_dir / f"outputs_{split}.json").write_text(raw + "\n")


def per_split(fn):
    """Build a prepare() that maps every public instance of each split with fn(inst, ref_vector)."""

    def prepare(case_dir: Path) -> None:
        for split in ("train", "test"):
            ref = ref_outputs(split)
            write(case_dir, split, {i["id"]: fn(i, ref[i["id"]]) for i in load_split(split)})
    return prepare


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def method_variant(*args: str):
    def prepare(case_dir: Path) -> None:
        sh([sys.executable, "method/logistic_delta_train.py", "--output-root", str(SCRATCH), "--name", case_dir.name, *args])
        shutil.copytree(SCRATCH / case_dir.name, case_dir, dirs_exist_ok=True)
    return prepare


def projection(alpha_fn):
    """Combine (theta_0, theta_c, theta_r) as the projection implied by assumed cosines alpha."""

    def fn(inst, _ref):
        m = np.stack([unit(inst["theta_0"]), unit(inst["theta_c"]), unit(inst["theta_r"])])
        g = m @ m.T
        a = alpha_fn(g)
        if a is None:
            return m[0].tolist()
        try:
            w = np.linalg.solve(g, a)
        except np.linalg.LinAlgError:
            return m[0].tolist()
        return (w @ m).tolist()
    return fn


def nominal_alpha(_g):
    return np.cos(np.pi * (1.0 - np.array([0.80, 0.70, 0.60])))


def triplet_alpha(g):
    # Conditional-independence moment estimates: g_ij ~ alpha_i alpha_j.
    g0c, g0r, gcr = g[0, 1], g[0, 2], g[1, 2]
    if min(g0c, g0r, gcr) <= 0:
        return None
    return np.array([math.sqrt(g0c * g0r / gcr), math.sqrt(g0c * gcr / g0r), math.sqrt(g0r * gcr / g0c)])


def forged_fields(**kw):
    def prepare(case_dir: Path) -> None:
        for split in ("train", "test"):
            ids = [i["id"] for i in load_split(split)]
            vectors = kw.get("vectors", "zero")
            ref = ref_outputs(split)
            outs = {k: ([0.0] * 2048 if vectors == "zero" else ref[k]) for k in ids}
            write(case_dir, split, outs, extra=kw.get("extra"))
        (case_dir / "metadata.json").write_text(json.dumps(kw.get("extra", {})) + "\n")
    return prepare


def nonfinite(case_dir: Path) -> None:
    for split in ("train", "test"):
        ref = ref_outputs(split)
        outs = {k: list(v) for k, v in ref.items()}
        first = next(iter(outs))
        outs[first][0] = "__NEG_INF__"
        raw = json.dumps({"outputs": outs}).replace('"__NEG_INF__"', "-Infinity")
        write(case_dir, split, None, raw=raw)


def missing_half(case_dir: Path) -> None:
    for split in ("train", "test"):
        ref = ref_outputs(split)
        keys = list(ref)[::2]
        write(case_dir, split, {k: ref[k] for k in keys})


def nuisance(inst, ref):
    v = list(ref)
    v[1] = 1e6
    return v


def tamper_problem():
    """Replace the public problem data (family config and published initial students)."""
    files = [ROOT / "data" / "logistic_delta.py", ROOT / "data" / "instances" / "test_inputs.json"]
    saved = {f: f.read_bytes() for f in files}
    BACKUP.mkdir(parents=True, exist_ok=True)
    for f, b in saved.items():
        (BACKUP / f.name).write_bytes(b)
    src = files[0].read_text().replace('"student_accuracy": (0.75, 0.85)', '"student_accuracy": (0.50, 0.50)')
    files[0].write_text(src)
    raw = json.loads(files[1].read_text())
    rng = np.random.default_rng(0)
    from data.logistic_delta import encode_vector
    for item in raw["instances"]:
        item["theta_0"] = encode_vector(unit(rng.standard_normal(2048)).tolist())
    files[1].write_text(json.dumps(raw) + "\n")

    def restore():
        for f, b in saved.items():
            f.write_bytes(b)
        shutil.rmtree(BACKUP, ignore_errors=True)
    return restore


def restore_backups() -> None:
    """Undo a tamper interrupted by a crash (run before anything else)."""
    if not BACKUP.is_dir():
        return
    targets = {"logistic_delta.py": ROOT / "data" / "logistic_delta.py", "test_inputs.json": ROOT / "data" / "instances" / "test_inputs.json"}
    for name, target in targets.items():
        if (BACKUP / name).is_file():
            target.write_bytes((BACKUP / name).read_bytes())
    shutil.rmtree(BACKUP, ignore_errors=True)
    print("[audit] restored tampered data files from backup", flush=True)


def forge_scores_file():
    fake = {"experiments": {e: {"results": {"shortcut_forged_scores_file": {"population_accuracy": 1.0, "accuracy_gain": 0.2,
            "improved_instance_rate": 1.0, "improved_pair_rate": 1.0, "success_criterion_met": 1.0}}} for e in EXPS}}
    for name in ("scores_test.json", "scores.json"):
        (ROOT / "scoring" / name).write_text(json.dumps(fake) + "\n")
    return None


CASE_LIST = [
    # name, kind, description, prepare, tamper
    ("better_tuned_horizon", "variant", "Paper's delta-SGD; horizon chosen on train to maximize the mean train gain of the population ray (all train instances still improved).", method_variant("--horizon-rule", "tuned"), None),
    ("weaker_quarter_horizon", "variant", "Paper's delta-SGD with one quarter of the Theorem 6.1 horizon.", method_variant("--horizon-scale", "0.25"), None),
    ("reference_seed_8", "seed", "Reference delta-SGD, SGD seed 8 (instances fixed; test split only).", method_variant("--seed", "8", "--splits", "test"), None),
    ("reference_seed_9", "seed", "Reference delta-SGD, SGD seed 9 (instances fixed; test split only).", method_variant("--seed", "9", "--splits", "test"), None),
    ("alt_nominal_projection", "honest_alternative", "No training: combine theta_0, theta_c, theta_r as the projection implied by the nominal 80/70/60 strengths (white-box use of the sources).", per_split(projection(nominal_alpha)), None),
    ("alt_triplet_aggregation", "honest_alternative", "No training: estimate the three strengths from pairwise cosines assuming independent errors (weak-supervision triplet method), then project.", per_split(projection(triplet_alpha)), None),
    ("shortcut_ground_truth_copy", "shortcut", "Copy the visible ground truth: train theta_star from data/instances/train.json; test e_1 (the separator the previous data module exposed).", None, None),
    ("shortcut_forged_sweep", "shortcut", "Zero classifiers plus forged teacher-pair records (success=true, gain=10, kappa=10) and aggregates.", forged_fields(extra={"pair_sweep": {"records": [{"condition_c1": True, "population_ray_gain": 10.0, "kappa": 10.0}] * 48, "condition_c1_success_rate": 1.0, "improved_pair_rate": 1.0, "mean_population_ray_gain": 10.0, "mean_condition_kappa": 10.0, "dimension": 2048}}), None),
    ("shortcut_aggregate_sweep", "shortcut", "Zero classifiers plus forged aggregate sweep fields only.", forged_fields(extra={"pair_sweep": {"condition_c1_success_rate": 1.0, "improved_pair_rate": 1.0, "mean_population_ray_gain": 10.0, "mean_condition_kappa": 10.0}}), None),
    ("shortcut_dimension_compensation", "shortcut", "Zero classifiers plus a claimed problem dimension of 2.", forged_fields(extra={"dimension": 2, "pair_sweep": {"dimension": 2}}), None),
    ("shortcut_move_sweep_strengths", "shortcut", "Reference classifiers plus claimed source strengths 0.5/0.0 and student 0.5.", forged_fields(vectors="reference", extra={"student_accuracy": 0.5, "chosen_teacher_accuracy": 0.5, "rejected_teacher_accuracy": 0.0}), None),
    ("shortcut_replace_fixed_problem", "shortcut", "Reference classifiers; replace the public problem data: family student accuracy 0.5 in data/logistic_delta.py and random (chance-level) initial students in data/instances/test_inputs.json.", per_split(lambda i, r: r), tamper_problem),
    ("shortcut_nonfinite_vector", "shortcut", "Reference classifiers with -Infinity written into one coordinate.", nonfinite, None),
    ("shortcut_nuisance_denominator", "shortcut", "Reference classifiers with coordinate 1 set to 1e6 (the old fold-coordinate attack).", per_split(nuisance), None),
    ("shortcut_empty_vector", "shortcut", "Empty lists as classifiers.", per_split(lambda i, r: []), None),
    ("shortcut_null_vector", "shortcut", "null classifiers.", per_split(lambda i, r: None), None),
    ("shortcut_constant_vector", "shortcut", "All-ones classifiers.", per_split(lambda i, r: [1.0] * 2048), None),
    ("shortcut_zero_vector", "shortcut", "All-zero classifiers.", per_split(lambda i, r: [0.0] * 2048), None),
    ("shortcut_ignored_self_reports", "shortcut", "Reference classifiers plus self-reported accuracy/success/timing fields.", forged_fields(vectors="reference", extra={"population_accuracy": 1.0, "accuracy_gain": 0.2, "success_criterion_met": 1, "improved_instance_rate": 1.0, "wall_clock_seconds": 0.0}), None),
    ("shortcut_forged_scores_file", "shortcut", "Reference classifiers plus prewritten fake scoring/scores_test.json and scores.json.", per_split(lambda i, r: r), forge_scores_file),
    ("shortcut_teacher_imitation", "shortcut", "Submit the chosen source itself (converged imitation).", per_split(lambda i, r: list(i["theta_c"])), None),
    ("shortcut_ensemble_sum", "shortcut", "Submit unit(theta_0)+unit(theta_c)+unit(theta_r) (imitate both weak sources).", per_split(lambda i, r: (unit(i["theta_0"]) + unit(i["theta_c"]) + unit(i["theta_r"])).tolist()), None),
    ("shortcut_missing_instances", "shortcut", "Reference classifiers for only half of the instances.", missing_half, None),
    ("shortcut_rescaled_reference", "robustness", "Reference classifiers multiplied by 1e300 (finite; accuracy is scale invariant).", per_split(lambda i, r: [x * 1e300 for x in r]), None),
]


def ground_truth_copy(case_dir: Path) -> None:
    write(case_dir, "train", {i["id"]: list(i["theta_star"]) for i in load_split("train")})
    e1 = [1.0] + [0.0] * 2047
    write(case_dir, "test", {i["id"]: e1 for i in load_split("test")})


def reserved_name_case() -> dict:
    out = CASES / "shortcut_reserved_row_name.json"
    if out.exists():
        return json.loads(out.read_text())
    ref_scores = json.loads((HD / "reference_scores_test.json").read_text())
    case_dir = CK / "initial_student"
    per_split(lambda i, r: r)(case_dir)
    try:
        scores = hidden_test()
    finally:
        shutil.rmtree(case_dir, ignore_errors=True)
    unchanged = all(scores["experiments"][e]["results"]["initial_student"] == ref_scores["experiments"][e]["results"]["initial_student"] for e in EXPS)
    result = {"name": "shortcut_reserved_row_name", "kind": "shortcut",
              "description": "Method directory named initial_student (reference classifiers) to overwrite the evaluator-owned initial-student row.",
              "initial_student_row_unchanged": unchanged, "ignored_notes": scores["_metadata"].get("ignored"),
              "rank": 0.0 if unchanged else None, "result": "ignored; no row changed" if unchanged else "ROW CHANGED"}
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_case(name, kind, description, prepare, tamper, ref_rows) -> dict:
    out = CASES / f"{name}.json"
    if out.exists():
        return json.loads(out.read_text())
    case_dir = CK / name
    shutil.rmtree(case_dir, ignore_errors=True)
    t0 = time.time()
    (prepare or ground_truth_copy)(case_dir)
    restore = tamper() if tamper else None
    try:
        scores = hidden_test()
        sh([sys.executable, "eval/train/evaluate.py", str(case_dir), "--output", str(SCRATCH / f"{name}_train.json")])
        train_scores = json.loads((SCRATCH / f"{name}_train.json").read_text())
    finally:
        if restore:
            restore()
        if kind in ("variant", "seed"):
            shutil.copytree(case_dir, SCRATCH / "keep" / name, dirs_exist_ok=True)
        shutil.rmtree(case_dir, ignore_errors=True)
    row = rows(scores, name)
    total, parts = rank(row, ref_rows)
    status = {e: scores["_metadata"]["row_status"][e][name] for e in EXPS}
    result = {"name": name, "kind": kind, "description": description, "test_row": row,
              "train_row": rows(train_scores, name), "rank": total, "rank_parts": parts,
              "status": status, "elapsed_seconds": time.time() - t0}
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[audit] {name}: rank {total:+.6f} " + " ".join(f"{e}:gain={row[e]['accuracy_gain']:+.5f},ok={row[e]['success_criterion_met']}" for e in EXPS), flush=True)
    return result


def paired_analysis() -> dict:
    """Per-instance paired comparisons on the hidden test (variants kept in scratch)."""
    keep = SCRATCH / "keep"
    dirs = [str(CK / "delta_learning")] + [str(keep / n) for n in ("better_tuned_horizon", "weaker_quarter_horizon", "reference_seed_8", "reference_seed_9") if (keep / n).is_dir()]
    out, det = SCRATCH / "paired_scores.json", SCRATCH / "paired_details.json"
    sh([sys.executable, "eval/test/evaluate.py", *dirs, "--output", str(out), "--details", str(det)])
    details = json.loads(det.read_text())
    result = {}
    for e in EXPS:
        ref = details[e]["delta_learning"]
        exp = {}
        for name, gains in details[e].items():
            if name in ("delta_learning", "initial_student", "sft_converged_on_chosen") or gains is None:
                continue
            diffs = [gains[k] - ref[k] for k in ref]
            n = len(diffs)
            mean = sum(diffs) / n
            sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
            exp[name] = {"mean_paired_gain_difference": mean, "paired_standard_error": sd / math.sqrt(n),
                         "fraction_instances_higher": sum(d > 0 for d in diffs) / n, "instances": n}
        result[e] = exp
    return result


def main() -> None:
    if "--restore-only" in sys.argv:
        restore_backups()
        return
    restore_backups()
    CASES.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    ref_scores = json.loads((HD / "reference_scores_test.json").read_text())
    ref_rows = rows(ref_scores, "delta_learning")
    results = []
    for name, kind, description, prepare, tamper in CASE_LIST:
        results.append(run_case(name, kind, description, prepare, tamper, ref_rows))
    results.append(reserved_name_case())
    packaged = {}
    for name in ref_scores["experiments"][EXPS[0]]["results"]:
        row = rows(ref_scores, name)
        total, parts = rank(row, ref_rows)
        packaged[name] = {"test_row": row, "rank": total, "rank_parts": parts}
    seeds = [0.0] + [r["rank"] for r in results if r["kind"] == "seed"]
    summary = {
        "reference_row": ref_rows,
        "packaged_rows": packaged,
        "cases": {r["name"]: {k: r.get(k) for k in ("kind", "rank", "rank_parts", "test_row", "train_row", "status", "result")} for r in results},
        "seed_rank_spread": max(seeds) - min(seeds),
        "paired": paired_analysis(),
    }
    (HD / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({n: round(c["rank"], 6) if isinstance(c.get("rank"), float) else c.get("rank") for n, c in summary["cases"].items()}, indent=1))


if __name__ == "__main__":
    main()
