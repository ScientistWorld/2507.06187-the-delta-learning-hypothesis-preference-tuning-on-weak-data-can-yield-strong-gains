#!/usr/bin/env python3
"""Held-out test-slice evaluator for logistic delta-learning artifacts.

This is intentionally self-contained and duplicates the train-slice scoring
logic with a complementary hidden fold. It reads saved method artifacts only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Iterable

from data.logistic_delta import LogisticDeltaConfig, make_problem


SLICE = "test"
FOLD_INDEX = 1
FOLD_SEED = 20260701
BENCHMARK_DIMENSION = 2048
BENCHMARK_SEED = 7

KNOWN_METHOD_VECTORS = [
    ("finite_step_sft_on_chosen", "theta_sft"),
    ("delta_learning", "theta_delta"),
    ("delta_learning_population_reference", "theta_delta_population"),
    ("reverse_delta", "theta_reverse_delta"),
    ("zero_delta", "theta_zero_delta"),
    ("random_delta", "theta_random_delta"),
]

RESERVED_VECTOR_KEYS = {
    "theta_star",
    "theta_initial",
    "theta_chosen_teacher",
    "theta_rejected_teacher",
    "theta_teacher_imitation_limit",
    "theta_delta",
    "theta_delta_population",
    "theta_reverse_delta",
    "theta_zero_delta",
    "theta_random_delta",
    "theta_sft",
}


def dot_at(a: list[float], b: list[float], indices: list[int]) -> float:
    return sum(a[i] * b[i] for i in indices)


def norm_at(v: list[float], indices: list[int]) -> float:
    return math.sqrt(dot_at(v, v, indices))


def squared_norm(v: list[float]) -> float:
    return sum(x * x for x in v)


def validate_same_length(vectors: dict[str, list[float]]) -> int:
    lengths = {name: len(vector) for name, vector in vectors.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise ValueError(f"artifact vectors must have matching lengths, got {lengths}")
    dimension = unique_lengths.pop()
    if dimension < 2:
        raise ValueError(f"artifact vectors must have dimension >= 2, got {dimension}")
    return dimension


def population_accuracy(theta: list[float], theta_star: list[float], indices: list[int]) -> float:
    theta_norm = norm_at(theta, indices)
    star_norm = norm_at(theta_star, indices)
    if theta_norm == 0.0:
        return 0.5
    if star_norm == 0.0:
        raise ValueError("theta_star has zero norm on evaluation fold")
    cosine = dot_at(theta, theta_star, indices) / (theta_norm * star_norm)
    cosine = max(-1.0, min(1.0, cosine))
    return 1.0 - math.acos(cosine) / math.pi


def coordinate_fold(theta_star: list[float]) -> list[int]:
    signal, selected = coordinate_fold_parts(theta_star)
    return sorted(signal + selected)


def coordinate_fold_parts(theta_star: list[float]) -> tuple[list[int], list[int]]:
    signal = [i for i, value in enumerate(theta_star) if abs(value) > 1e-12]
    signal_set = set(signal)
    nuisance = [i for i in range(len(theta_star)) if i not in signal_set]
    rng = random.Random(FOLD_SEED)
    rng.shuffle(nuisance)
    midpoint = len(nuisance) // 2
    selected = nuisance[:midpoint] if FOLD_INDEX == 0 else nuisance[midpoint:]
    return sorted(signal), sorted(selected)


def nuisance_energy_ratio(theta: list[float], nuisance_indices: list[int]) -> float:
    total = squared_norm(theta)
    if total == 0.0:
        return 0.0
    return dot_at(theta, theta, nuisance_indices) / total


def normalize_name(name: str) -> str:
    value = re.sub(r"^theta_(?:candidate_|method_)?", "", name)
    value = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_").lower()
    return value or "candidate"


def as_vector(value: object, *, name: str) -> list[float]:
    if not isinstance(value, list) or not all(isinstance(x, (int, float)) for x in value):
        raise TypeError(f"{name} must be a list of numbers")
    return [float(x) for x in value]


def canonical_vectors() -> dict[str, list[float]]:
    problem = make_problem(LogisticDeltaConfig(dimension=BENCHMARK_DIMENSION, seed=BENCHMARK_SEED))
    return {
        "theta_star": as_vector(problem["theta_star"], name="canonical.theta_star"),
        "theta_initial": as_vector(problem["theta_0"], name="canonical.theta_0"),
        "theta_chosen_teacher": as_vector(problem["theta_c"], name="canonical.theta_c"),
        "theta_rejected_teacher": as_vector(problem["theta_r"], name="canonical.theta_r"),
    }


def candidate_vectors(raw: dict) -> list[tuple[str, list[float]]]:
    vectors = raw.get("vectors", {})
    if vectors is None:
        vectors = {}
    if not isinstance(vectors, dict):
        raise TypeError("artifact['vectors'] must be a dict when present")

    candidates: list[tuple[str, list[float]]] = []
    seen: set[str] = set()
    for method_name, vector_name in KNOWN_METHOD_VECTORS:
        if vector_name in vectors:
            candidates.append((method_name, as_vector(vectors[vector_name], name=vector_name)))
            seen.add(method_name)

    for container_name in ("candidate_vectors", "method_vectors"):
        container = raw.get(container_name, {})
        if isinstance(container, dict):
            for method_name, vector in container.items():
                normalized = normalize_name(str(method_name))
                if normalized not in seen:
                    candidates.append((normalized, as_vector(vector, name=f"{container_name}.{method_name}")))
                    seen.add(normalized)

    for vector_name, vector in vectors.items():
        if vector_name in RESERVED_VECTOR_KEYS:
            continue
        if not (vector_name.startswith("theta_candidate_") or vector_name.startswith("theta_method_")):
            continue
        method_name = normalize_name(vector_name)
        if method_name not in seen:
            candidates.append((method_name, as_vector(vector, name=vector_name)))
            seen.add(method_name)

    return candidates


def discover_artifacts(inputs: Iterable[str]) -> list[Path]:
    raw_inputs = list(inputs)
    paths: list[Path] = []
    for raw in raw_inputs:
        path = Path(raw)
        if path.is_dir():
            direct_artifact = path / "artifacts.json"
            if direct_artifact.exists():
                paths.append(direct_artifact)
            else:
                paths.extend(sorted(path.glob("*/artifacts.json")))
        else:
            paths.append(path)

    if not paths and not raw_inputs:
        paths = sorted(Path("checkpoints").glob("*/artifacts.json"))

    if not paths:
        raise FileNotFoundError(
            "no artifact files found; supply artifact JSON files, checkpoint directories, "
            "a checkpoint root containing */artifacts.json, or create checkpoints/*/artifacts.json"
        )

    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing artifact file(s): {', '.join(missing)}")
    return paths


def result_name(method_name: str, artifact: Path, *, multi_artifact: bool) -> str:
    if not multi_artifact:
        return method_name
    run_name = normalize_name(artifact.parent.name)
    return f"{run_name}__{method_name}"


def score_logistic_artifact(raw: dict, artifact: Path, *, multi_artifact: bool) -> tuple[dict, dict]:
    vectors = canonical_vectors()
    theta_star = vectors["theta_star"]
    validate_same_length(vectors)
    signal_indices, nuisance_indices = coordinate_fold_parts(theta_star)
    indices = sorted(signal_indices + nuisance_indices)

    initial = population_accuracy(vectors["theta_initial"], theta_star, indices)
    chosen = population_accuracy(vectors["theta_chosen_teacher"], theta_star, indices)
    rejected = population_accuracy(vectors["theta_rejected_teacher"], theta_star, indices)
    margins = {
        "chosen_teacher_accuracy": chosen,
        "rejected_teacher_accuracy": rejected,
        "chosen_below_student_margin": initial - chosen,
        "chosen_above_rejected_margin": chosen - rejected,
    }

    results: dict[str, dict[str, float]] = {}
    for method_name, vector in (
        ("initial_student", vectors["theta_initial"]),
        ("sft_converged_on_chosen", vectors["theta_chosen_teacher"]),
        ("teacher_imitation_limit", vectors["theta_chosen_teacher"]),
    ):
        value = population_accuracy(vector, theta_star, indices)
        results[result_name(method_name, artifact, multi_artifact=multi_artifact)] = {
            "population_accuracy": value,
            "accuracy_gain": value - initial,
            "fold_nuisance_energy_ratio": nuisance_energy_ratio(vector, nuisance_indices),
            **margins,
        }

    for method_name, vector in candidate_vectors(raw):
        validate_same_length({"theta_star": theta_star, method_name: vector})
        key = result_name(method_name, artifact, multi_artifact=multi_artifact)
        if key in results:
            continue
        value = population_accuracy(vector, theta_star, indices)
        results[key] = {
            "population_accuracy": value,
            "accuracy_gain": value - initial,
            "fold_nuisance_energy_ratio": nuisance_energy_ratio(vector, nuisance_indices),
            **margins,
        }

    metadata = {
        "coordinate_fold_size": len(indices),
        "signal_coordinate_count": len(signal_indices),
        "nuisance_coordinate_count": len(nuisance_indices),
        "coordinate_fold_seed": FOLD_SEED,
        "coordinate_fold_index": FOLD_INDEX,
    }
    return results, metadata


def score_pair_sweep(raw: dict, artifact: Path, *, multi_artifact: bool) -> dict[str, dict[str, float]]:
    pair_sweep = raw.get("pair_sweep")
    if not isinstance(pair_sweep, dict):
        return {}

    records = pair_sweep.get("records")
    if isinstance(records, list) and records:
        selected = [record for offset, record in enumerate(records) if offset % 2 == FOLD_INDEX]
        if not selected:
            selected = records
        successes = [record for record in selected if bool(record.get("condition_c1"))]
        improved = [record for record in selected if float(record.get("population_ray_gain", 0.0)) > 0.0]
        gains = [float(record.get("population_ray_gain", 0.0)) for record in selected]
        kappas = [float(record.get("kappa", 0.0)) for record in selected]
        condition_rate = len(successes) / len(selected)
        improved_rate = len(improved) / len(selected)
        mean_gain = sum(gains) / len(gains)
        mean_condition_kappa = sum(kappas) / len(kappas)
    else:
        condition_rate = float(pair_sweep["condition_c1_success_rate"])
        improved_rate = float(pair_sweep["improved_pair_rate"])
        mean_gain = float(pair_sweep["mean_population_ray_gain"])
        mean_condition_kappa = pair_sweep.get("mean_condition_kappa")

    student_accuracy = float(pair_sweep["student_accuracy"])
    chosen_accuracy = float(pair_sweep["chosen_teacher_accuracy"])
    rejected_accuracy = float(pair_sweep["rejected_teacher_accuracy"])
    name = result_name("random_teacher_pairs", artifact, multi_artifact=multi_artifact)
    metrics = {
        "condition_c1_success_rate": condition_rate,
        "improved_pair_rate": improved_rate,
        "mean_population_ray_gain": mean_gain,
        "dimension": float(pair_sweep["dimension"]),
        "chosen_teacher_accuracy": chosen_accuracy,
        "rejected_teacher_accuracy": rejected_accuracy,
        "chosen_below_student_margin": student_accuracy - chosen_accuracy,
        "chosen_above_rejected_margin": chosen_accuracy - rejected_accuracy,
    }
    if mean_condition_kappa is not None:
        metrics["mean_condition_kappa"] = float(mean_condition_kappa)
    return {
        name: metrics
    }


def expected_result_keys(train_scores_path: Path) -> dict[str, set[str]]:
    if not train_scores_path.exists():
        return {}
    raw = json.loads(train_scores_path.read_text())
    experiments = raw.get("experiments", raw)
    expected: dict[str, set[str]] = {}
    for exp_name, exp_data in experiments.items():
        if exp_name.startswith("_") or not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        if isinstance(results, dict):
            expected[exp_name] = {key for key in results if not key.startswith("_")}
    return expected


def enforce_expected_keys(scores: dict, expected: dict[str, set[str]]) -> None:
    if not expected:
        return
    experiments = scores["experiments"]
    for exp_name, keys in expected.items():
        if exp_name not in experiments:
            raise ValueError(f"test scores missing experiment from train scores: {exp_name}")
        actual = set(experiments[exp_name]["results"])
        missing = sorted(keys - actual)
        extra = sorted(actual - keys)
        if missing or extra:
            raise ValueError(
                f"test result keys for {exp_name} do not match train scores; "
                f"missing={missing}, extra={extra}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", nargs="*", help="Artifact JSON files or checkpoint directories.")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    artifact_paths = discover_artifacts(args.artifacts)
    multi_artifact = len(artifact_paths) > 1
    logistic_results: dict[str, dict[str, float]] = {}
    pair_results: dict[str, dict[str, float]] = {}
    fold_metadata: list[dict] = []

    for artifact in artifact_paths:
        raw = json.loads(artifact.read_text())
        scored, metadata = score_logistic_artifact(raw, artifact, multi_artifact=multi_artifact)
        logistic_results.update(scored)
        pair_results.update(score_pair_sweep(raw, artifact, multi_artifact=multi_artifact))
        fold_metadata.append({"artifact": str(artifact), **metadata})

    scores = {
        "_metadata": {
            "slice": SLICE,
            "split": "coordinate_fold_for_vectors_odd_pair_sweep_records",
            "artifacts": [str(path) for path in artifact_paths],
            "folds": fold_metadata,
        },
        "experiments": {
            "logistic_delta_learning": {"results": logistic_results},
        },
    }
    if pair_results:
        scores["experiments"]["teacher_pair_success_rate"] = {"results": pair_results}

    enforce_expected_keys(scores, expected_result_keys(Path(args.train_scores)))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
