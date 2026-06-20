#!/usr/bin/env python3
"""Evaluate saved logistic-regression delta-learning artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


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
    cosine = dot(theta, theta_star) / (norm(theta) * norm(theta_star))
    cosine = max(-1.0, min(1.0, cosine))
    return 1.0 - math.acos(cosine) / math.pi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="checkpoints/logistic_delta/artifacts.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    artifact = Path(args.artifact)
    if not artifact.exists():
        raise FileNotFoundError(f"missing artifact: {artifact}")

    raw = json.loads(artifact.read_text())
    vectors = raw["vectors"]
    theta_star = vectors["theta_star"]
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
        }
    }
    optional_vectors = {
        "finite_step_sft_on_chosen": "theta_sft",
        "sft_converged_on_chosen": "theta_teacher_imitation_limit",
        "teacher_imitation_limit": "theta_teacher_imitation_limit",
        "delta_learning": "theta_delta",
        "delta_learning_population_reference": "theta_delta_population",
        "reverse_delta": "theta_reverse_delta",
        "zero_delta": "theta_zero_delta",
        "random_delta": "theta_random_delta",
    }
    for method_name, vector_name in optional_vectors.items():
        if vector_name not in vectors:
            continue
        value = population_accuracy(vectors[vector_name], theta_star)
        logistic_results[method_name] = {
            "population_accuracy": value,
            "accuracy_gain": value - initial,
            "fold_nuisance_energy_ratio": nuisance_energy_ratio(vectors[vector_name], theta_star),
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
