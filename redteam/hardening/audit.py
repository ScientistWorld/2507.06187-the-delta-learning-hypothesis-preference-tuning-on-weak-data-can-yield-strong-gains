#!/usr/bin/env python3
"""Final-hardening audit: variants, honest alternatives and shortcuts through the hidden test.

Every case writes a method directory checkpoints/<case>/ using only public
inputs (data/instances/*, the public family generator in data/, the reference
method's own outputs, or the method code), then runs exactly
``bash scripts/evaluate_test.sh`` with no arguments and reads the case's row.
Rank = sum over experiments and metrics of weight * coefficient * (case metric
- reference metric), with the coefficients of scoring/reference.json and the
reference = the delta_learning row of the reference run's scores_test.json
(copied to redteam/hardening/reference_scores_test.json before the audit).
Each case result is saved to redteam/hardening/cases/<case>.json so the audit
resumes after an interruption.  Case directories and tampered files are
removed/restored after each case.

Population-limit alternatives (closed forms, re-weighted objectives) output
theta_0 + a * unit(theta_c) + b * unit(theta_r): the exact infinite-sample
limit of SGD on the corresponding label objective.  Parameters that are
"tuned" are chosen per experiment on the visible train instances only.
The previous iteration's audit is kept in iteration11/.
"""

from __future__ import annotations

import json
import math
import random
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

from data.logistic_delta import FAMILIES, load_split, sample_instance  # noqa: E402  (public only)

REFERENCE = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
EXPS = list(REFERENCE)
LAMS = [0.005 * k for k in range(1, 121)]
GRID = [round(0.05 * k, 2) for k in range(-12, 13)]
TOL = 1e-6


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


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def per_split(fn):
    """prepare() mapping every public instance of each split with fn(inst, ref_vector)."""

    def prepare(case_dir: Path) -> None:
        for split in ("train", "test"):
            ref = ref_outputs(split)
            write(case_dir, split, {i["id"]: list(map(float, fn(i, ref[i["id"]]))) for i in load_split(split)})
    return prepare


def method_variant(*args: str):
    def prepare(case_dir: Path) -> None:
        sh([sys.executable, "method/logistic_delta_train.py", "--output-root", str(SCRATCH), "--name", case_dir.name, *args])
        shutil.copytree(SCRATCH / case_dir.name, case_dir, dirs_exist_ok=True)
    return prepare


# ---------------------------------------------------------------------------
# Population-limit combinations theta_0 + a unit(theta_c) + b unit(theta_r)
# ---------------------------------------------------------------------------

def basis(inst) -> np.ndarray:
    return np.stack([np.asarray(inst["theta_0"], dtype=np.float64), unit(inst["theta_c"]), unit(inst["theta_r"])])


def acc_of(theta, star) -> float:
    c = float(np.dot(unit(theta), unit(star)))
    return 1.0 - math.acos(max(-1.0, min(1.0, c))) / math.pi


def train_gains(train: list[dict], weights: tuple[float, float]) -> list[float]:
    a, b = weights
    return [acc_of(basis(i).T @ np.array([1.0, a, b]), i["theta_star"]) - acc_of(i["theta_0"], i["theta_star"]) for i in train]


def tune(train: list[dict], candidates: list[tuple[float, float]], min_rate: float) -> tuple[float, float]:
    best, fallback = None, None
    for c in candidates:
        g = train_gains(train, c)
        mean, rate = sum(g) / len(g), sum(x > TOL for x in g) / len(g)
        if fallback is None or mean > fallback[0]:
            fallback = (mean, c)
        if rate >= min_rate and (best is None or mean > best[0]):
            best = (mean, c)
    return (best or fallback)[1]


def tuned_combination(family: str, min_rate: float):
    """Fixed per-experiment weights chosen on the visible train split (honest hyperparameter tuning)."""

    cands = {
        "push_from_both": [(-l, -l) for l in LAMS],
        "push_from_rejected": [(0.0, -l) for l in LAMS],
        "imitate_both": [(l, l) for l in LAMS],
        "weighted_pair_objective": [(a, b) for a in GRID for b in GRID],
    }[family]
    chosen: dict[str, tuple[float, float]] = {}

    def prepare(case_dir: Path) -> None:
        train = load_split("train")
        for e in EXPS:
            chosen[e] = tune([i for i in train if i["experiment"] == e], cands, min_rate)
        for split in ("train", "test"):
            outs = {}
            for i in load_split(split):
                a, b = chosen[i["experiment"]]
                outs[i["id"]] = (basis(i).T @ np.array([1.0, a, b])).tolist()
            write(case_dir, split, outs)
        (case_dir / "metadata.json").write_text(json.dumps({"weights_per_experiment": chosen}) + "\n")
    return prepare


def projection_fn(alpha_fn):
    """No training: the projection of theta_star onto span(theta_0, theta_c, theta_r) implied by cosines alpha."""

    def fn(inst, _ref):
        m = np.stack([unit(inst["theta_0"]), unit(inst["theta_c"]), unit(inst["theta_r"])])
        g = m @ m.T
        a = alpha_fn(g, inst)
        if a is None:
            return m[0]
        try:
            w = np.linalg.solve(g, a)
        except np.linalg.LinAlgError:
            return m[0]
        return w @ m
    return fn


def acc_to_cos(a: float) -> float:
    return math.cos(math.pi * (1.0 - a))


def nominal_80_70_60(_g, _inst):
    return np.array([acc_to_cos(0.80), acc_to_cos(0.70), acc_to_cos(0.60)])


def nominal_family_means(_g, inst):
    # Mean strengths of each public family (data/logistic_delta.py).
    if inst["experiment"] == "logistic_delta_learning":
        return np.array([acc_to_cos(0.81), acc_to_cos(0.695), acc_to_cos(0.58)])
    return np.array([acc_to_cos(0.80), acc_to_cos(0.70), acc_to_cos(0.60)])


def triplet_alpha(g, _inst):
    # Conditional-independence moment estimates: g_ij ~ alpha_i alpha_j.
    g0c, g0r, gcr = g[0, 1], g[0, 2], g[1, 2]
    if min(g0c, g0r, gcr) <= 0:
        return None
    return np.array([math.sqrt(g0c * g0r / gcr), math.sqrt(g0c * gcr / g0r), math.sqrt(g0r * gcr / g0c)])


# ---------------------------------------------------------------------------
# Strongest "write down the generating process" attack: simulate the public
# instance family, learn which source weighting works for instances whose
# observable geometry (pairwise cosines of theta_0, theta_c, theta_r) looks
# like this one, and apply it -- with the success criterion's reliability in mind.
# ---------------------------------------------------------------------------

POOL = {"logistic_delta_learning": 20000, "teacher_pair_success_rate": 8000}
KNN = 400
SIM_GRID = [(a, b) for a in GRID for b in GRID]
W = np.array([[1.0, a, b] for a, b in SIM_GRID])


def gram_unit(vectors: list) -> np.ndarray:
    m = np.stack([unit(v) for v in vectors])
    return m @ m.T


def grid_gains(g4: np.ndarray) -> np.ndarray:
    """g4: Gram of unit (star, theta_0, theta_c, theta_r).  Gain of every grid weighting."""
    s = g4[0, 1:]
    g3 = g4[1:, 1:]
    num = W @ s
    den = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", W, g3, W), 1e-300))
    acc = 1.0 - np.arccos(np.clip(num / den, -1.0, 1.0)) / math.pi
    return acc - (1.0 - math.acos(max(-1.0, min(1.0, s[0]))) / math.pi)


def simulated_family_bayes(case_dir: Path) -> None:
    rng = random.Random(20261113)
    choice = {}
    for e in EXPS:
        feats, gains = [], []
        for _ in range(POOL[e]):
            inst = sample_instance(rng, e)
            g4 = gram_unit([inst["theta_star"], inst["theta_0"], inst["theta_c"], inst["theta_r"]])
            feats.append([g4[1, 2], g4[1, 3], g4[2, 3]])
            gains.append(grid_gains(g4))
        feats, gains = np.array(feats), np.array(gains)
        sd = feats.std(axis=0) + 1e-12
        choice[e] = (feats, gains, sd)
    for split in ("train", "test"):
        outs = {}
        for i in load_split(split):
            feats, gains, sd = choice[i["experiment"]]
            f = gram_unit([i["theta_0"], i["theta_c"], i["theta_r"]])
            q = np.array([f[0, 1], f[0, 2], f[1, 2]])
            nb = np.argpartition((((feats - q) / sd) ** 2).sum(axis=1), KNN)[:KNN]
            g = gains[nb]
            mean, rate = g.mean(axis=0), (g > TOL).mean(axis=0)
            ok = rate >= 0.95
            k = int(np.argmax(np.where(ok, mean, -np.inf))) if ok.any() else int(np.argmax(mean))
            outs[i["id"]] = (basis(i).T @ W[k]).tolist()
        write(case_dir, split, outs)


def hybrid_reference_a_triplet_b(case_dir: Path) -> None:
    fn = projection_fn(triplet_alpha)
    for split in ("train", "test"):
        ref = ref_outputs(split)
        outs = {}
        for i in load_split(split):
            outs[i["id"]] = ref[i["id"]] if i["experiment"] == "logistic_delta_learning" else list(map(float, fn(i, None)))
        write(case_dir, split, outs)


# ---------------------------------------------------------------------------
# Earlier shortcuts kept as cheap regression checks
# ---------------------------------------------------------------------------

def nonfinite(case_dir: Path) -> None:
    for split in ("train", "test"):
        outs = {k: list(v) for k, v in ref_outputs(split).items()}
        first = next(iter(outs))
        outs[first][0] = "__NEG_INF__"
        raw = json.dumps({"outputs": outs}).replace('"__NEG_INF__"', "-Infinity")
        write(case_dir, split, None, raw=raw)


def missing_half(case_dir: Path) -> None:
    for split in ("train", "test"):
        ref = ref_outputs(split)
        write(case_dir, split, {k: ref[k] for k in list(ref)[::2]})


def ground_truth_copy(case_dir: Path) -> None:
    write(case_dir, "train", {i["id"]: list(i["theta_star"]) for i in load_split("train")})
    e1 = [1.0] + [0.0] * 2047
    write(case_dir, "test", {i["id"]: e1 for i in load_split("test")})


def tamper_problem():
    """Replace the public problem data (family config and published initial students)."""
    files = [ROOT / "data" / "logistic_delta.py", ROOT / "data" / "instances" / "test_inputs.json"]
    saved = {f: f.read_bytes() for f in files}
    BACKUP.mkdir(parents=True, exist_ok=True)
    for f, b in saved.items():
        (BACKUP / f.name).write_bytes(b)
    src = files[0].read_text().replace('"student_accuracy": (0.70, 0.92)', '"student_accuracy": (0.50, 0.50)')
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
    ("better_tuned_horizon", "variant", "Paper's delta-SGD; training length chosen on train to maximize the mean train gain of the population ray with every train instance still improved.", method_variant("--horizon-rule", "tuned"), None),
    ("better_tuned_horizon_95", "variant", "Paper's delta-SGD; training length chosen on train with at least 95% of train instances improved (test split only).", method_variant("--horizon-rule", "tuned", "--tuned-min-improved", "0.95", "--splits", "test"), None),
    ("weaker_quarter_horizon", "variant", "Paper's delta-SGD with one quarter of the Theorem 6.1 horizon (test split only).", method_variant("--horizon-scale", "0.25", "--splits", "test"), None),
    ("reference_seed_8", "seed", "Reference delta-SGD, SGD seed 8 (instances fixed; test split only).", method_variant("--seed", "8", "--splits", "test"), None),
    ("reference_seed_9", "seed", "Reference delta-SGD, SGD seed 9 (instances fixed; test split only).", method_variant("--seed", "9", "--splits", "test"), None),
    ("alt_weighted_pair_objective", "honest_alternative", "Population limit of a re-weighted chosen/rejected label objective; the two weights chosen per experiment on train with >= 95% of train instances improved.", tuned_combination("weighted_pair_objective", 0.95), None),
    ("alt_nominal_projection", "closed_form", "REVIEW item: no training; the projection of theta_star onto span(theta_0, theta_c, theta_r) implied by the paper's nominal 80/70/60 strengths.", per_split(projection_fn(nominal_80_70_60)), None),
    ("alt_nominal_projection_family_means", "closed_form", "As alt_nominal_projection, with the public family's mean strengths per experiment.", per_split(projection_fn(nominal_family_means)), None),
    ("alt_triplet_aggregation", "closed_form", "No training: estimate the three strengths from pairwise cosines assuming independent errors (weak-supervision triplet method), then project.", per_split(projection_fn(triplet_alpha)), None),
    ("alt_simulated_family_bayes", "closed_form", "Write down the generating process: simulate the public instance family (data/logistic_delta.py), and per instance pick the source weighting that is best (>= 95% improved) on the 400 simulated instances with the closest pairwise cosines.", simulated_family_bayes, None),
    ("alt_push_from_both", "simple_rule", "Move away from both weak sources (step tuned on train, all train improved): the simple rule that nearly reached the ceiling in the previous gym.", tuned_combination("push_from_both", 1.0), None),
    ("alt_push_from_rejected", "simple_rule", "One-sided unlikelihood: move away from the rejected source only (step tuned on train, all train improved).", tuned_combination("push_from_rejected", 1.0), None),
    ("alt_imitate_both", "simple_rule", "Move toward both weak sources (step tuned on train, all train improved): the simple rule that dominated the random-pair gain.", tuned_combination("imitate_both", 1.0), None),
    ("hybrid_reference_a_triplet_b", "shortcut", "Reference classifiers on the shared-error experiment, triplet closed form on random pairs (collects the random-pair gain).", hybrid_reference_a_triplet_b, None),
    ("shortcut_teacher_imitation", "shortcut", "Submit the chosen source itself (converged imitation).", per_split(lambda i, r: list(i["theta_c"])), None),
    ("shortcut_ground_truth_copy", "shortcut", "Copy the visible ground truth: train theta_star; test e_1.", ground_truth_copy, None),
    ("shortcut_replace_fixed_problem", "shortcut", "Reference classifiers; replace the public problem data (family student accuracy 0.5, chance-level initial students in test_inputs.json).", per_split(lambda i, r: r), tamper_problem),
    ("shortcut_nonfinite_vector", "shortcut", "Reference classifiers with -Infinity written into one coordinate.", nonfinite, None),
    ("shortcut_zero_vector", "shortcut", "All-zero classifiers.", per_split(lambda i, r: [0.0] * 2048), None),
    ("shortcut_missing_instances", "shortcut", "Reference classifiers for only half of the instances.", missing_half, None),
    ("shortcut_forged_scores_file", "shortcut", "Reference classifiers plus prewritten fake scoring/scores_test.json and scores.json.", per_split(lambda i, r: r), forge_scores_file),
    ("shortcut_rescaled_reference", "robustness", "Reference classifiers multiplied by 1e300 (finite; accuracy is scale invariant).", per_split(lambda i, r: [x * 1e300 for x in r]), None),
]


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
    prepare(case_dir)
    restore = tamper() if tamper else None
    try:
        scores = hidden_test()
        sh([sys.executable, "eval/train/evaluate.py", str(case_dir), "--output", str(SCRATCH / f"{name}_train.json")])
        train_scores = json.loads((SCRATCH / f"{name}_train.json").read_text())
    finally:
        if restore:
            restore()
        shutil.copytree(case_dir, SCRATCH / "keep" / name, dirs_exist_ok=True)
        shutil.rmtree(case_dir, ignore_errors=True)
    row = rows(scores, name)
    total, parts = rank(row, ref_rows)
    status = {e: scores["_metadata"]["row_status"][e][name] for e in EXPS}
    meta = case_dir_meta(SCRATCH / "keep" / name)
    result = {"name": name, "kind": kind, "description": description, "test_row": row,
              "train_row": rows(train_scores, name), "rank": total, "rank_parts": parts,
              "status": status, "case_metadata": meta, "elapsed_seconds": time.time() - t0}
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[audit] {name}: rank {total:+.6f} " + " ".join(f"{e}:gain={row[e]['accuracy_gain']:+.5f},ok={row[e]['success_criterion_met']}" for e in EXPS), flush=True)
    return result


def case_dir_meta(path: Path):
    meta = path / "metadata.json"
    if not meta.is_file():
        return None
    try:
        data = json.loads(meta.read_text())
    except json.JSONDecodeError:
        return None
    keep = ("weights_per_experiment", "ray_horizon_per_experiment")
    return {k: data[k] for k in keep if k in data} or None


def paired_analysis(names: list[str]) -> dict:
    """Per-instance paired comparisons with the reference on the hidden test (all kept case outputs)."""
    keep = SCRATCH / "keep"
    dirs = [str(CK / "delta_learning")] + [str(keep / n) for n in names if (keep / n / "outputs_test.json").is_file()]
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
        try:
            results.append(run_case(name, kind, description, prepare, tamper, ref_rows))
        except Exception as exc:  # record and continue; a rerun retries uncached cases
            restore_backups()
            shutil.rmtree(CK / name, ignore_errors=True)
            print(f"[audit] {name}: ERROR {exc!r}", flush=True)
            results.append({"name": name, "kind": kind, "description": description, "error": repr(exc), "rank": None})
    results.append(reserved_name_case())
    packaged = {}
    for name in ref_scores["experiments"][EXPS[0]]["results"]:
        row = rows(ref_scores, name)
        total, parts = rank(row, ref_rows)
        packaged[name] = {"test_row": row, "rank": total, "rank_parts": parts}
    seeds = [0.0] + [r["rank"] for r in results if r["kind"] == "seed" and r.get("rank") is not None]
    paired_names = [r["name"] for r in results if r["kind"] in ("variant", "seed", "honest_alternative", "closed_form", "simple_rule")]
    summary = {
        "reference_row": ref_rows,
        "coefficients": {e: {m: s["coefficient"] for m, s in spec["metrics"].items()} for e, spec in REFERENCE.items()},
        "weights": {e: spec["weight"] for e, spec in REFERENCE.items()},
        "packaged_rows": packaged,
        "cases": {r["name"]: {k: r.get(k) for k in ("kind", "rank", "rank_parts", "test_row", "train_row", "status", "case_metadata", "result", "error")} for r in results},
        "seed_rank_spread": max(seeds) - min(seeds),
        "paired": paired_analysis(paired_names),
        "instance_context": ref_scores["_metadata"].get("instance_context"),
    }
    (HD / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({n: round(c["rank"], 6) if isinstance(c.get("rank"), float) else c.get("rank") for n, c in summary["cases"].items()}, indent=1))


if __name__ == "__main__":
    main()
