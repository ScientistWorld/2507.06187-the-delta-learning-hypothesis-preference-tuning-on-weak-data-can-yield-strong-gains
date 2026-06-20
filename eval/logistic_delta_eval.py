#!/usr/bin/env python3
"""Evaluate saved logistic-regression delta-learning artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def population_accuracy(theta: np.ndarray, theta_star: np.ndarray) -> float:
    cosine = float(np.dot(theta, theta_star) / (np.linalg.norm(theta) * np.linalg.norm(theta_star)))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return 1.0 - float(np.arccos(cosine) / np.pi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="checkpoints/logistic_delta/artifacts.npz")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    artifact = Path(args.artifact)
    if not artifact.exists():
        raise FileNotFoundError(f"missing artifact: {artifact}")

    arrays = np.load(artifact)
    theta_star = arrays["theta_star"]
    initial = population_accuracy(arrays["theta_initial"], theta_star)
    chosen = population_accuracy(arrays["theta_chosen_teacher"], theta_star)
    rejected = population_accuracy(arrays["theta_rejected_teacher"], theta_star)
    delta = population_accuracy(arrays["theta_delta"], theta_star)
    sft = population_accuracy(arrays["theta_sft"], theta_star)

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
