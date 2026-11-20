#!/usr/bin/env python3
"""Held-out test-slice evaluator for the weak-supervision linear benchmark.

Self-contained linear scoring (imports nothing from data/, method/ or
eval/train/).  The test instances -- ground truth theta_star, the initial
student theta_0 and the two weak sources -- are read from
eval/test/test_instances.json, which only this directory holds.  Methods see
the public inputs (theta_0, theta_c, theta_r) in data/instances/test_inputs.json.

Every method directory ``checkpoints/<name>/`` is scored as one result row
named ``<name>``.  The outputs file must map each test instance id to the
submitted classifier (a list of DIMENSION finite numbers):

    {"outputs": {"ldl_test_000": [..2048 numbers..], ...}}

The language experiment additionally reads safe model weights. No method-reported score is read.  For each instance the evaluator
computes the analytic population 0-1 accuracy under x ~ N(0, I):

    accuracy = 1 - arccos(cos(theta, theta_star)) / pi

and the gain over the evaluator's own initial student.  Per experiment a row
reports the mean accuracy, the mean gain, the fraction of instances improved
(gain > IMPROVEMENT_TOLERANCE) and ``success_criterion_met``: 1 only if every
instance has a valid output, the mean gain is positive and at least
SUCCESS_MIN_IMPROVED_RATE of instances improved.  A row with any missing or
invalid output (wrong length, non-numeric, NaN/Infinity, all zeros) is scored
as failed with floor values.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import importlib.util
import re
import struct
from pathlib import Path

SLICE = "test"
ROOT = Path(__file__).resolve().parents[2]
INSTANCE_FILE = Path(__file__).resolve().parent / "test_instances.json"
OUTPUT_FILE = "outputs_test.json"
ALL_OUTPUT_FILES = ("outputs_train.json", "outputs_test.json")
DIMENSION = 2048

EXPERIMENTS = {
    "logistic_delta_learning": "improved_instance_rate",
    "teacher_pair_success_rate": "improved_pair_rate",
}
SUCCESS_MIN_IMPROVED_RATE = 0.90
IMPROVEMENT_TOLERANCE = 1e-6
FAILED_VALUES = {"population_accuracy": 0.0, "accuracy_gain": -1.0, "rate": 0.0, "success_criterion_met": 0.0}

# Rows owned by the evaluator: classifiers it builds from its own instances.
EVAL_OWNED_ROWS = {
    "initial_student": "theta_0",
    "sft_converged_on_chosen": "theta_c",
}


class InvalidOutput(ValueError):
    pass


def _reject_constant(name: str):
    raise InvalidOutput(f"non-finite JSON constant {name!r}")


def strict_json(path: Path):
    return json.loads(path.read_text(), parse_constant=_reject_constant)


def decode(text: str) -> list[float]:
    raw = base64.b64decode(text.encode("ascii"))
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def to_unit(value: object) -> list[float]:
    if not isinstance(value, list):
        raise InvalidOutput("output is not a list of numbers")
    if len(value) != DIMENSION:
        raise InvalidOutput(f"output has length {len(value)}, expected {DIMENSION}")
    floats = []
    for x in value:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise InvalidOutput("output contains a non-numeric entry")
        try:
            f = float(x)
        except OverflowError as exc:
            raise InvalidOutput("output entry overflows float") from exc
        if not math.isfinite(f):
            raise InvalidOutput("output contains a non-finite entry")
        floats.append(f)
    scale = max(abs(x) for x in floats)
    if scale == 0.0:
        raise InvalidOutput("output is the zero vector")
    scaled = [x / scale for x in floats]
    n = math.sqrt(math.fsum(x * x for x in scaled))
    if not (math.isfinite(n) and n > 0.0):
        raise InvalidOutput("output norm is not finite and positive")
    return [x / n for x in scaled]


def cosine(u: list[float], v: list[float]) -> float:
    return max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(u, v))))


def accuracy_from_cosine(c: float) -> float:
    return 1.0 - math.acos(c) / math.pi


def load_instances() -> dict[str, list[dict]]:
    raw = json.loads(INSTANCE_FILE.read_text())
    grouped: dict[str, list[dict]] = {name: [] for name in EXPERIMENTS}
    for item in raw["instances"]:
        inst = {"id": item["id"]}
        for key in ("theta_star", "theta_0", "theta_c", "theta_r"):
            inst[key] = to_unit(decode(item[key]))
        inst["initial_accuracy"] = accuracy_from_cosine(cosine(inst["theta_0"], inst["theta_star"]))
        grouped[item["experiment"]].append(inst)
    return grouped


def normalize_name(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_").lower()
    return value or "method"


def discover_methods(inputs: list[str]) -> tuple[list[tuple[str, Path]], list[dict]]:
    if inputs:
        dirs = []
        for raw in inputs:
            path = Path(raw)
            dirs.append(path.parent if path.is_file() else path)
    else:
        root = ROOT / "checkpoints"
        dirs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    methods: list[tuple[str, Path]] = []
    notes: list[dict] = []
    used: set[str] = set()
    for directory in dirs:
        name = normalize_name(directory.name)
        if name in EVAL_OWNED_ROWS:
            notes.append({"directory": str(directory), "renamed": "submitted_" + name})
            name = "submitted_" + name
        base, k = name, 2
        while name in used:
            name = f"{base}_{k}"
            k += 1
        used.add(name)
        methods.append((name, directory))
    return methods, notes


def load_outputs(directory: Path) -> tuple[dict | None, str | None]:
    path = directory / OUTPUT_FILE
    if not path.is_file():
        return None, f"missing {OUTPUT_FILE}"
    try:
        raw = strict_json(path)
    except (InvalidOutput, ValueError, OSError, OverflowError) as exc:
        return None, f"unreadable {OUTPUT_FILE}: {exc}"
    outputs = raw.get("outputs") if isinstance(raw, dict) else None
    if not isinstance(outputs, dict):
        return None, f"{OUTPUT_FILE} has no 'outputs' mapping"
    return outputs, None


def failed_row(rate_metric: str) -> dict[str, float]:
    return {
        "population_accuracy": FAILED_VALUES["population_accuracy"],
        "accuracy_gain": FAILED_VALUES["accuracy_gain"],
        rate_metric: FAILED_VALUES["rate"],
        "success_criterion_met": FAILED_VALUES["success_criterion_met"],
    }


def summarize(accuracies: list[float], gains: list[float], rate_metric: str) -> dict[str, float]:
    n = len(gains)
    mean_gain = math.fsum(gains) / n
    rate = sum(g > IMPROVEMENT_TOLERANCE for g in gains) / n
    success = float(mean_gain > 0.0 and rate >= SUCCESS_MIN_IMPROVED_RATE)
    return {
        "population_accuracy": math.fsum(accuracies) / n,
        "accuracy_gain": mean_gain,
        rate_metric: rate,
        "success_criterion_met": success,
    }


def score_vectors(instances: list[dict], outputs: dict | None, error: str | None, rate_metric: str):
    if error is not None:
        return failed_row(rate_metric), {"valid": False, "reason": error}, None
    accuracies, gains = [], []
    for inst in instances:
        if inst["id"] not in outputs:
            return failed_row(rate_metric), {"valid": False, "reason": f"missing output for {inst['id']}"}, None
        try:
            u = to_unit(outputs[inst["id"]])
        except InvalidOutput as exc:
            return failed_row(rate_metric), {"valid": False, "reason": f"{inst['id']}: {exc}"}, None
        acc = accuracy_from_cosine(cosine(u, inst["theta_star"]))
        accuracies.append(acc)
        gains.append(acc - inst["initial_accuracy"])
    observed = summarize(accuracies, gains, rate_metric)
    ok = bool(observed["success_criterion_met"])
    return (observed if ok else failed_row(rate_metric)), {"valid": ok, "observed": observed}, dict(zip((i["id"] for i in instances), gains))


def instance_context(instances: list[dict]) -> dict:
    acc = lambda v, s: accuracy_from_cosine(cosine(v, s))  # noqa: E731
    student, chosen, rejected, c1, imitation_hurts = [], [], [], [], []
    for inst in instances:
        s, t0, tc, tr = inst["theta_star"], inst["theta_0"], inst["theta_c"], inst["theta_r"]
        a0, ac, ar = cosine(t0, s), cosine(tc, s), cosine(tr, s)
        student.append(acc(t0, s))
        chosen.append(acc(tc, s))
        rejected.append(acc(tr, s))
        v = [c - r for c, r in zip(tc, tr)]
        kappa = (ac - ar) - a0 * math.fsum(x * y for x, y in zip(t0, v))
        c1.append(kappa > 0.0)
        imitation_hurts.append(ac - a0 * cosine(t0, tc) < 0.0)
    n = len(instances)
    stats = lambda xs: {"mean": math.fsum(xs) / n, "min": min(xs), "max": max(xs)}  # noqa: E731
    return {
        "instances": n,
        "student_accuracy": stats(student),
        "chosen_source_accuracy": stats(chosen),
        "rejected_source_accuracy": stats(rejected),
        "fraction_chosen_below_student": sum(c < s for c, s in zip(chosen, student)) / n,
        "fraction_rejected_below_chosen": sum(r < c for r, c in zip(rejected, chosen)) / n,
        "fraction_condition_c1_holds": sum(c1) / n,
        "fraction_where_imitating_chosen_lowers_accuracy": sum(imitation_hurts) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="*", help="Optional method directories (default: every checkpoints/*/).")
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_test.json"))
    parser.add_argument("--details", default=None, help="Optional path for per-instance gains.")
    args = parser.parse_args()

    grouped = load_instances()
    methods, notes = discover_methods(args.methods)
    loaded = {name: load_outputs(directory) for name, directory in methods}

    experiments: dict[str, dict] = {}
    status: dict[str, dict] = {}
    details: dict[str, dict] = {}
    context: dict[str, dict] = {}
    for experiment, rate_metric in EXPERIMENTS.items():
        instances = grouped[experiment]
        context[experiment] = instance_context(instances)
        results: dict[str, dict] = {}
        exp_status: dict[str, dict] = {}
        exp_details: dict[str, dict] = {}
        for row, key in EVAL_OWNED_ROWS.items():
            outputs = {inst["id"]: inst[key] for inst in instances}
            results[row], exp_status[row], exp_details[row] = score_vectors(instances, outputs, None, rate_metric)
            exp_status[row]["evaluator_owned"] = True
        for name, _directory in methods:
            outputs, error = loaded[name]
            results[name], exp_status[name], exp_details[name] = score_vectors(instances, outputs, error, rate_metric)
        experiments[experiment] = {"results": results}
        status[experiment] = exp_status
        details[experiment] = exp_details

    spec = importlib.util.spec_from_file_location("local_style_evaluator", Path(__file__).parent / "style" / "evaluate.py")
    style = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style)
    experiments[style.EXPERIMENT], status[style.EXPERIMENT], context[style.EXPERIMENT] = style.evaluate_methods(methods)
    # Complete failure vectors prevent metric compensation under ANY positive
    # coefficients and ANY later across-attempt normalization. Diagnostics keep
    # the actual measurements so the scientific controls remain interpretable.
    all_names = set().union(*(set(e["results"]) for e in experiments.values()))
    for name in all_names:
        failure = any(not bool(e["results"].get(name, {}).get("success_criterion_met", 0)) for e in experiments.values())
        if failure:
            for experiment, e in experiments.items():
                values = e["results"].get(name, {})
                status[experiment].setdefault(name, {})["before_global_gate"] = dict(values)
                if experiment == style.EXPERIMENT:
                    e["results"][name] = dict(style.FLOOR)
                else:
                    e["results"][name] = failed_row(EXPERIMENTS[experiment])
    scores = {
        "_metadata": {
            "slice": SLICE,
            "metric": "analytic population 0-1 accuracy under x ~ N(0, I), all coordinates",
            "dimension": DIMENSION,
            "success_min_improved_rate": SUCCESS_MIN_IMPROVED_RATE,
            "improvement_tolerance": IMPROVEMENT_TOLERANCE,
            "failed_row_values": FAILED_VALUES,
            "methods": {name: str(directory) for name, directory in methods},
            "ignored": notes,
            "row_status": status,
            "instance_context": context,
        },
        "experiments": experiments,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    if args.details:
        Path(args.details).write_text(json.dumps(details, indent=1) + "\n")
    summary = {exp: {row: {k: round(v, 6) for k, v in vals.items()} for row, vals in data["results"].items()}
               for exp, data in experiments.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
