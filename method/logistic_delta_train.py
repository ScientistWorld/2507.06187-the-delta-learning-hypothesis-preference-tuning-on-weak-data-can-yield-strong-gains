#!/usr/bin/env python3
"""Run the paper's logistic-regression delta-learning procedure.

This implements the Section 6 population version of the preference update.
For logistic regression with pseudo-labels from a chosen and rejected teacher,
the paper derives the exact update direction

    theta <- theta + lambda * (theta_c / ||theta_c|| - theta_r / ||theta_r||).

The supervised baseline is the direct weak-teacher imitation endpoint: fitting
the chosen teacher's pseudo-label rule, which is weaker than the initial
student by construction.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/logistic_delta")
    parser.add_argument("--dimension", type=int, default=2048)
    parser.add_argument("--horizon", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    config = LogisticDeltaConfig(dimension=args.dimension, seed=args.seed)
    problem = make_problem(config)
    theta_star = list(problem["theta_star"])  # type: ignore[arg-type]
    theta_delta = train_delta_population(problem, args.horizon)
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
            "theta_sft": theta_sft,
        },
        "population_accuracies": {
            "initial_student": population_accuracy(list(problem["theta_0"]), theta_star),  # type: ignore[arg-type]
            "chosen_teacher": population_accuracy(list(problem["theta_c"]), theta_star),  # type: ignore[arg-type]
            "rejected_teacher": population_accuracy(list(problem["theta_r"]), theta_star),  # type: ignore[arg-type]
            "delta_learning": population_accuracy(theta_delta, theta_star),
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
