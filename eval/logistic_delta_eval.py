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

    vectors = json.loads(artifact.read_text())["vectors"]
    theta_star = vectors["theta_star"]
    initial = population_accuracy(vectors["theta_initial"], theta_star)
    chosen = population_accuracy(vectors["theta_chosen_teacher"], theta_star)
    rejected = population_accuracy(vectors["theta_rejected_teacher"], theta_star)
    delta = population_accuracy(vectors["theta_delta"], theta_star)
    delta_population = population_accuracy(vectors["theta_delta_population"], theta_star)
    reverse = population_accuracy(vectors["theta_reverse_delta"], theta_star)
    zero = population_accuracy(vectors["theta_zero_delta"], theta_star)
    sft = population_accuracy(vectors["theta_sft"], theta_star)

    scores = {
        "experiments": {
            "logistic_delta_learning": {
                "results": {
                    "initial_student": {
                        "population_accuracy": initial,
                        "accuracy_gain": 0.0,
                        "chosen_teacher_accuracy": chosen,
                        "rejected_teacher_accuracy": rejected,
                    },
                    "sft_on_chosen": {
                        "population_accuracy": sft,
                        "accuracy_gain": sft - initial,
                        "chosen_teacher_accuracy": chosen,
                        "rejected_teacher_accuracy": rejected,
                    },
                    "delta_learning": {
                        "population_accuracy": delta,
                        "accuracy_gain": delta - initial,
                        "chosen_teacher_accuracy": chosen,
                        "rejected_teacher_accuracy": rejected,
                    },
                    "delta_learning_population_reference": {
                        "population_accuracy": delta_population,
                        "accuracy_gain": delta_population - initial,
                        "chosen_teacher_accuracy": chosen,
                        "rejected_teacher_accuracy": rejected,
                    },
                    "reverse_delta": {
                        "population_accuracy": reverse,
                        "accuracy_gain": reverse - initial,
                        "chosen_teacher_accuracy": chosen,
                        "rejected_teacher_accuracy": rejected,
                    },
                    "zero_delta": {
                        "population_accuracy": zero,
                        "accuracy_gain": zero - initial,
                        "chosen_teacher_accuracy": chosen,
                        "rejected_teacher_accuracy": rejected,
                    },
                }
            }
        }
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
