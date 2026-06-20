#!/usr/bin/env python3
"""Run the paper's logistic-regression delta-learning procedure.

Implements Section 6.1: pseudo-labels are produced by a stronger weak teacher
and a weaker teacher; the student is updated with the preference loss
L_pref = -(log p_theta(y_c|x) - log p_theta(y_r|x)). For logistic regression
this yields the SGD update theta <- theta + eta * mean((y_c - y_r) x).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.logistic_delta import LogisticDeltaConfig, make_problem, population_accuracy, sample_batch


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def train_delta(problem: dict[str, np.ndarray | float], steps: int, batch_size: int, lr: float, seed: int):
    rng = np.random.default_rng(seed)
    theta = np.array(problem["theta_0"], dtype=np.float64).copy()
    theta_star = np.array(problem["theta_star"], dtype=np.float64)
    theta_c = np.array(problem["theta_c"], dtype=np.float64)
    theta_r = np.array(problem["theta_r"], dtype=np.float64)

    for _ in range(steps):
        x, _, y_c, y_r = sample_batch(rng, theta_star, theta_c, theta_r, batch_size)
        theta += lr * np.mean((y_c - y_r)[:, None] * x, axis=0)
    return theta


def train_sft(problem: dict[str, np.ndarray | float], steps: int, batch_size: int, lr: float, seed: int):
    rng = np.random.default_rng(seed)
    theta = np.array(problem["theta_0"], dtype=np.float64).copy()
    theta_star = np.array(problem["theta_star"], dtype=np.float64)
    theta_c = np.array(problem["theta_c"], dtype=np.float64)
    theta_r = np.array(problem["theta_r"], dtype=np.float64)

    for _ in range(steps):
        x, _, y_c, _ = sample_batch(rng, theta_star, theta_c, theta_r, batch_size)
        probs = sigmoid(x @ theta)
        theta += lr * np.mean((y_c - probs)[:, None] * x, axis=0)
    return theta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/logistic_delta")
    parser.add_argument("--dimension", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--delta-lr", type=float, default=0.045)
    parser.add_argument("--sft-lr", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    config = LogisticDeltaConfig(dimension=args.dimension, seed=args.seed)
    problem = make_problem(config)
    theta_star = np.array(problem["theta_star"], dtype=np.float64)

    delta_theta = train_delta(problem, args.steps, args.batch_size, args.delta_lr, args.seed + 1)
    sft_theta = train_sft(problem, args.steps, args.batch_size, args.sft_lr, args.seed + 2)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "artifacts.npz",
        theta_star=theta_star,
        theta_initial=np.array(problem["theta_0"], dtype=np.float64),
        theta_chosen_teacher=np.array(problem["theta_c"], dtype=np.float64),
        theta_rejected_teacher=np.array(problem["theta_r"], dtype=np.float64),
        theta_delta=delta_theta,
        theta_sft=sft_theta,
    )
    metadata = {
        "config": vars(args),
        "condition_c1_kappa": problem["kappa"],
        "teacher_delta_cosine": problem["teacher_delta"],
        "population_accuracies": {
            "initial_student": population_accuracy(np.array(problem["theta_0"]), theta_star),
            "chosen_teacher": population_accuracy(np.array(problem["theta_c"]), theta_star),
            "rejected_teacher": population_accuracy(np.array(problem["theta_r"]), theta_star),
            "delta_learning": population_accuracy(delta_theta, theta_star),
            "sft_on_chosen": population_accuracy(sft_theta, theta_star),
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
