#!/usr/bin/env python3
"""Run the paper's Section 6 logistic-regression delta-learning procedure.

The paper trains an intercept-free logistic-regression student on Gaussian
covariates with pseudo-labels from a chosen teacher and a weaker rejected
teacher. For one preference pair, Eq. 7 gives the naive preference gradient

    grad_theta L_pref = -(y_c - y_r) x,

so SGD moves the student in the empirical delta direction. The proof also
derives the corresponding population direction; this script records both the
empirical SGD iterate and that population reference for diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from data.logistic_delta import (
    LogisticDeltaConfig,
    add_scaled,
    make_problem,
    population_accuracy,
    unit,
)


def train_delta_population(problem: dict[str, object], horizon: float) -> list[float]:
    theta_0 = list(problem["theta_0"])  # type: ignore[arg-type]
    theta_c = unit(list(problem["theta_c"]))  # type: ignore[arg-type]
    theta_r = unit(list(problem["theta_r"]))  # type: ignore[arg-type]
    v_delta = [c - r for c, r in zip(theta_c, theta_r)]
    return add_scaled(theta_0, v_delta, horizon / math.sqrt(2.0 * math.pi))


def train_delta_sgd(
    problem: dict[str, object],
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    reverse: bool = False,
    zero_delta: bool = False,
) -> list[float]:
    """Empirical mini-batch SGD for Eq. 6-7 using fresh Gaussian covariates."""

    rng = np.random.default_rng(seed)
    theta = np.asarray(list(problem["theta_0"]), dtype=np.float64)  # type: ignore[arg-type]
    theta_c = np.asarray(unit(list(problem["theta_c"])), dtype=np.float64)  # type: ignore[arg-type]
    theta_r = np.asarray(unit(list(problem["theta_r"])), dtype=np.float64)  # type: ignore[arg-type]
    if zero_delta:
        theta_r = theta_c.copy()
    d = theta.shape[0]

    for _ in range(steps):
        x = rng.standard_normal((batch_size, d), dtype=np.float64)
        yc = (x @ theta_c >= 0.0).astype(np.float64)
        yr = (x @ theta_r >= 0.0).astype(np.float64)
        label_delta = yc - yr
        if reverse:
            label_delta = -label_delta
        theta += learning_rate * (label_delta @ x) / batch_size
    return theta.tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/logistic_delta")
    parser.add_argument("--dimension", type=int, default=2048)
    parser.add_argument("--horizon", type=float, default=0.20)
    parser.add_argument("--sgd-steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=0.00125)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    config = LogisticDeltaConfig(dimension=args.dimension, seed=args.seed)
    problem = make_problem(config)
    theta_star = list(problem["theta_star"])  # type: ignore[arg-type]
    theta_delta_population = train_delta_population(problem, args.horizon)
    theta_delta = train_delta_sgd(
        problem,
        steps=args.sgd_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed + 100,
    )
    theta_reverse = train_delta_sgd(
        problem,
        steps=args.sgd_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed + 200,
        reverse=True,
    )
    theta_zero = train_delta_sgd(
        problem,
        steps=args.sgd_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed + 300,
        zero_delta=True,
    )
    theta_sft = list(problem["theta_c"])  # type: ignore[arg-type]

    artifact = {
        "config": vars(args),
        "condition_c1_kappa": problem["kappa"],
        "teacher_delta_cosine": problem["teacher_delta_cosine"],
        "vectors": {
            "theta_star": theta_star,
            "theta_initial": problem["theta_0"],
            "theta_chosen_teacher": problem["theta_c"],
            "theta_rejected_teacher": problem["theta_r"],
            "theta_delta": theta_delta,
            "theta_delta_population": theta_delta_population,
            "theta_reverse_delta": theta_reverse,
            "theta_zero_delta": theta_zero,
            "theta_sft": theta_sft,
        },
        "population_accuracies": {
            "initial_student": population_accuracy(list(problem["theta_0"]), theta_star),  # type: ignore[arg-type]
            "chosen_teacher": population_accuracy(list(problem["theta_c"]), theta_star),  # type: ignore[arg-type]
            "rejected_teacher": population_accuracy(list(problem["theta_r"]), theta_star),  # type: ignore[arg-type]
            "delta_learning": population_accuracy(theta_delta, theta_star),
            "delta_learning_population_reference": population_accuracy(theta_delta_population, theta_star),
            "reverse_delta": population_accuracy(theta_reverse, theta_star),
            "zero_delta": population_accuracy(theta_zero, theta_star),
            "sft_on_chosen": population_accuracy(theta_sft, theta_star),
        },
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "artifacts.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (output_dir / "metadata.json").write_text(json.dumps({k: v for k, v in artifact.items() if k != "vectors"}, indent=2) + "\n")
    print(json.dumps(artifact["population_accuracies"], indent=2))


if __name__ == "__main__":
    main()
