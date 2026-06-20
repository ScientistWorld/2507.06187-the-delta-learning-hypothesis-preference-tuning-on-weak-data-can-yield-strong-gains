#!/usr/bin/env python3
"""Supervised weak-teacher baseline for the logistic delta benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.logistic_delta import LogisticDeltaConfig, make_problem, population_accuracy, unit


def sigmoid(values: np.ndarray) -> np.ndarray:
    return np.where(values >= 0.0, 1.0 / (1.0 + np.exp(-values)), np.exp(values) / (1.0 + np.exp(values)))


def train_chosen_label_sft(
    problem: dict[str, object],
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    theta = np.asarray(list(problem["theta_0"]), dtype=np.float64)  # type: ignore[arg-type]
    theta_c = np.asarray(unit(list(problem["theta_c"])), dtype=np.float64)  # type: ignore[arg-type]
    d = theta.shape[0]

    for _ in range(steps):
        x = rng.standard_normal((batch_size, d), dtype=np.float64)
        yc = (x @ theta_c >= 0.0).astype(np.float64)
        gradient = ((sigmoid(x @ theta) - yc) @ x) / batch_size
        theta -= learning_rate * gradient
    return theta.tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/logistic_sft")
    parser.add_argument("--dimension", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    config = LogisticDeltaConfig(dimension=args.dimension, seed=args.seed)
    problem = make_problem(config)
    theta_star = list(problem["theta_star"])  # type: ignore[arg-type]
    theta_sft = train_chosen_label_sft(
        problem,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed + 350,
    )
    theta_teacher = list(problem["theta_c"])  # type: ignore[arg-type]

    artifact = {
        "config": vars(args),
        "vectors": {
            "theta_star": theta_star,
            "theta_initial": problem["theta_0"],
            "theta_chosen_teacher": problem["theta_c"],
            "theta_rejected_teacher": problem["theta_r"],
            "theta_sft": theta_sft,
            "theta_teacher_imitation_limit": theta_teacher,
        },
        "population_accuracies": {
            "initial_student": population_accuracy(list(problem["theta_0"]), theta_star),  # type: ignore[arg-type]
            "chosen_teacher": population_accuracy(list(problem["theta_c"]), theta_star),  # type: ignore[arg-type]
            "rejected_teacher": population_accuracy(list(problem["theta_r"]), theta_star),  # type: ignore[arg-type]
            "finite_step_sft_on_chosen": population_accuracy(theta_sft, theta_star),
            "sft_converged_on_chosen": population_accuracy(theta_teacher, theta_star),
            "teacher_imitation_limit": population_accuracy(theta_teacher, theta_star),
        },
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "artifacts.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (output_dir / "metadata.json").write_text(json.dumps({k: v for k, v in artifact.items() if k != "vectors"}, indent=2) + "\n")
    print(json.dumps(artifact["population_accuracies"], indent=2))


if __name__ == "__main__":
    main()
