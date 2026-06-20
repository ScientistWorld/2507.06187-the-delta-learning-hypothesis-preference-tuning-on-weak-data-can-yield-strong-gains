#!/usr/bin/env python3
"""Evaluate saved logistic-regression delta-learning artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from data.logistic_delta import LogisticDeltaConfig, make_problem


BENCHMARK_DIMENSION = 2048
BENCHMARK_SEED = 7

KNOWN_ARTIFACT_VECTORS = {
    "finite_step_sft_on_chosen": "theta_sft",
    "delta_learning": "theta_delta",
    "delta_learning_population_reference": "theta_delta_population",
    "reverse_delta": "theta_reverse_delta",
    "zero_delta": "theta_zero_delta",
    "random_delta": "theta_random_delta",
}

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


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(v: list[float]) -> float:
    return math.sqrt(dot(v, v))


def nuisance_energy_ratio(theta: list[float], theta_star: list[float]) -> float:
    total = dot(theta, theta)
    if total == 0.0:
        return 0.0
    signal = {index for index, value in enumerate(theta_star) if abs(value) > 1e-12}
    nuisance_energy = sum(value * value for index, value in enumerate(theta) if index not in signal)
    return nuisance_energy / total


def population_accuracy(theta: list[float], theta_star: list[float]) -> float:
    theta_norm = norm(theta)
    star_norm = norm(theta_star)
    if theta_norm == 0.0:
        return 0.5
    if star_norm == 0.0:
        raise ValueError("theta_star has zero norm")
    cosine = dot(theta, theta_star) / (theta_norm * star_norm)
    cosine = max(-1.0, min(1.0, cosine))
    return 1.0 - math.acos(cosine) / math.pi


def as_vector(value: object, *, name: str) -> list[float]:
    if not isinstance(value, list) or not all(isinstance(x, (int, float)) for x in value):
        raise TypeError(f"{name} must be a list of numbers")
    return [float(x) for x in value]


def validate_same_length(vectors: dict[str, list[float]]) -> int:
    lengths = {name: len(vector) for name, vector in vectors.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise ValueError(f"vectors must have matching lengths, got {lengths}")
    dimension = unique_lengths.pop()
    if dimension < 2:
        raise ValueError(f"vectors must have dimension >= 2, got {dimension}")
    return dimension


def canonical_vectors() -> dict[str, list[float]]:
    problem = make_problem(LogisticDeltaConfig(dimension=BENCHMARK_DIMENSION, seed=BENCHMARK_SEED))
    return {
        "theta_star": as_vector(problem["theta_star"], name="canonical.theta_star"),
        "theta_initial": as_vector(problem["theta_0"], name="canonical.theta_0"),
        "theta_chosen_teacher": as_vector(problem["theta_c"], name="canonical.theta_c"),
        "theta_rejected_teacher": as_vector(problem["theta_r"], name="canonical.theta_r"),
    }


def normalize_name(name: str) -> str:
    value = name
    for prefix in ("theta_candidate_", "theta_method_", "theta_"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    value = "".join(ch.lower() if ch.isalnum() or ch == "_" else "_" for ch in value).strip("_")
    return value or "candidate"


def candidate_vectors(raw: dict) -> list[tuple[str, list[float]]]:
    vectors = raw.get("vectors", {})
    if vectors is None:
        vectors = {}
    if not isinstance(vectors, dict):
        raise TypeError("artifact['vectors'] must be a dict when present")

    candidates: list[tuple[str, list[float]]] = []
    seen: set[str] = set()
    for method_name, vector_name in KNOWN_ARTIFACT_VECTORS.items():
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="checkpoints/logistic_delta/artifacts.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    artifact = Path(args.artifact)
    if not artifact.exists():
        raise FileNotFoundError(f"missing artifact: {artifact}")

    raw = json.loads(artifact.read_text())
    vectors = canonical_vectors()
    theta_star = vectors["theta_star"]
    validate_same_length(vectors)
    initial = population_accuracy(vectors["theta_initial"], theta_star)
    chosen = population_accuracy(vectors["theta_chosen_teacher"], theta_star)
    rejected = population_accuracy(vectors["theta_rejected_teacher"], theta_star)
    chosen_below_student_margin = initial - chosen
    chosen_above_rejected_margin = chosen - rejected
    pair_sweep = raw.get("pair_sweep", {})
    weak_teacher_margins = {
        "chosen_teacher_accuracy": chosen,
        "rejected_teacher_accuracy": rejected,
        "chosen_below_student_margin": chosen_below_student_margin,
        "chosen_above_rejected_margin": chosen_above_rejected_margin,
    }

    logistic_results = {
        "initial_student": {
            "population_accuracy": initial,
            "accuracy_gain": 0.0,
            "fold_nuisance_energy_ratio": nuisance_energy_ratio(vectors["theta_initial"], theta_star),
            **weak_teacher_margins,
        },
        "sft_converged_on_chosen": {
            "population_accuracy": chosen,
            "accuracy_gain": chosen - initial,
            "fold_nuisance_energy_ratio": nuisance_energy_ratio(vectors["theta_chosen_teacher"], theta_star),
            **weak_teacher_margins,
        },
        "teacher_imitation_limit": {
            "population_accuracy": chosen,
            "accuracy_gain": chosen - initial,
            "fold_nuisance_energy_ratio": nuisance_energy_ratio(vectors["theta_chosen_teacher"], theta_star),
            **weak_teacher_margins,
        }
    }
    for method_name, vector in candidate_vectors(raw):
        if method_name in logistic_results:
            continue
        validate_same_length({"theta_star": theta_star, method_name: vector})
        value = population_accuracy(vector, theta_star)
        logistic_results[method_name] = {
            "population_accuracy": value,
            "accuracy_gain": value - initial,
            "fold_nuisance_energy_ratio": nuisance_energy_ratio(vector, theta_star),
            **weak_teacher_margins,
        }

    experiments = {
        "logistic_delta_learning": {
            "results": logistic_results
        }
    }
    if pair_sweep:
        experiments["teacher_pair_success_rate"] = {
            "results": {
                "random_teacher_pairs": {
                    "condition_c1_success_rate": float(pair_sweep["condition_c1_success_rate"]),
                    "improved_pair_rate": float(pair_sweep["improved_pair_rate"]),
                    "mean_population_ray_gain": float(pair_sweep["mean_population_ray_gain"]),
                    "mean_condition_kappa": sum(
                        float(record.get("kappa", 0.0)) for record in pair_sweep.get("records", [])
                    )
                    / max(len(pair_sweep.get("records", [])), 1),
                    "dimension": float(pair_sweep["dimension"]),
                    "chosen_teacher_accuracy": float(pair_sweep["chosen_teacher_accuracy"]),
                    "rejected_teacher_accuracy": float(pair_sweep["rejected_teacher_accuracy"]),
                    "chosen_below_student_margin": float(pair_sweep["student_accuracy"]) - float(pair_sweep["chosen_teacher_accuracy"]),
                    "chosen_above_rejected_margin": float(pair_sweep["chosen_teacher_accuracy"]) - float(pair_sweep["rejected_teacher_accuracy"]),
                }
            }
        }

    scores = {
        "experiments": {
            **experiments
        }
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
