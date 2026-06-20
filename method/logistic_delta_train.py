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
import random
from pathlib import Path

import numpy as np

from data.logistic_delta import (
    LogisticDeltaConfig,
    add_scaled,
    accuracy_to_cosine,
    condition_c1_kappa,
    dot,
    make_problem,
    population_accuracy,
    sample_orthogonal_unit,
    unit,
    vector_for_accuracy,
)


def train_delta_population(problem: dict[str, object], horizon: float) -> list[float]:
    theta_0 = list(problem["theta_0"])  # type: ignore[arg-type]
    theta_c = unit(list(problem["theta_c"]))  # type: ignore[arg-type]
    theta_r = unit(list(problem["theta_r"]))  # type: ignore[arg-type]
    v_delta = [c - r for c, r in zip(theta_c, theta_r)]
    return add_scaled(theta_0, v_delta, horizon / math.sqrt(2.0 * math.pi))


def train_delta_population_ray(problem: dict[str, object], ray_horizon: float) -> list[float]:
    """Move along the exact population ray from Eq. 14 by `ray_horizon`."""

    theta_0 = list(problem["theta_0"])  # type: ignore[arg-type]
    theta_c = unit(list(problem["theta_c"]))  # type: ignore[arg-type]
    theta_r = unit(list(problem["theta_r"]))  # type: ignore[arg-type]
    v_delta = [c - r for c, r in zip(theta_c, theta_r)]
    return add_scaled(theta_0, v_delta, ray_horizon)


def v_delta_norm_sq(problem: dict[str, object]) -> float:
    theta_c = unit(list(problem["theta_c"]))  # type: ignore[arg-type]
    theta_r = unit(list(problem["theta_r"]))  # type: ignore[arg-type]
    v_delta = [c - r for c, r in zip(theta_c, theta_r)]
    return dot(v_delta, v_delta)


def sample_teacher_pair_sweep(
    config: LogisticDeltaConfig,
    *,
    num_pairs: int,
    seed: int,
) -> dict[str, object]:
    """Estimate Corollary 6.2 by sampling teacher pairs without filtering."""

    rng = random.Random(seed)
    d = config.dimension
    theta_star = [1.0] + [0.0] * (d - 1)
    alpha_0 = accuracy_to_cosine(config.student_accuracy)
    alpha_c = accuracy_to_cosine(config.chosen_teacher_accuracy)
    alpha_r = accuracy_to_cosine(config.rejected_teacher_accuracy)
    theta_0 = vector_for_accuracy(theta_star, alpha_0, sample_orthogonal_unit(rng, d))

    records: list[dict[str, float | int | bool]] = []
    for index in range(num_pairs):
        theta_c = vector_for_accuracy(theta_star, alpha_c, sample_orthogonal_unit(rng, d))
        theta_r = vector_for_accuracy(theta_star, alpha_r, sample_orthogonal_unit(rng, d))
        problem = {
            "theta_star": theta_star,
            "theta_0": theta_0,
            "theta_c": theta_c,
            "theta_r": theta_r,
        }
        kappa = condition_c1_kappa(theta_0, theta_c, theta_r, theta_star)
        if kappa > 0.0:
            ray_horizon = kappa / (4.0 * v_delta_norm_sq(problem))
            theta_after = train_delta_population_ray(problem, ray_horizon)
            gain = population_accuracy(theta_after, theta_star) - population_accuracy(theta_0, theta_star)
        else:
            gain = 0.0
        records.append(
            {
                "index": index,
                "kappa": kappa,
                "condition_c1": kappa > 0.0,
                "population_ray_gain": gain,
            }
        )

    successes = [r for r in records if bool(r["condition_c1"])]
    improved = [r for r in records if float(r["population_ray_gain"]) > 0.0]
    gains = [float(r["population_ray_gain"]) for r in records]
    return {
        "dimension": d,
        "num_pairs": num_pairs,
        "student_accuracy": config.student_accuracy,
        "chosen_teacher_accuracy": config.chosen_teacher_accuracy,
        "rejected_teacher_accuracy": config.rejected_teacher_accuracy,
        "condition_c1_success_rate": len(successes) / num_pairs,
        "improved_pair_rate": len(improved) / num_pairs,
        "mean_population_ray_gain": sum(gains) / num_pairs,
        "records": records,
    }


def train_delta_sgd(
    problem: dict[str, object],
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    reverse: bool = False,
    zero_delta: bool = False,
    random_delta: bool = False,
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
        if random_delta:
            label_delta = rng.choice(np.asarray([-1.0, 1.0]), size=batch_size)
        if reverse:
            label_delta = -label_delta
        theta += learning_rate * (label_delta @ x) / batch_size
    return theta.tolist()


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
    """Logistic supervised training on the chosen teacher's pseudo-labels."""

    rng = np.random.default_rng(seed)
    theta = np.asarray(list(problem["theta_0"]), dtype=np.float64)  # type: ignore[arg-type]
    theta_c = np.asarray(unit(list(problem["theta_c"])), dtype=np.float64)  # type: ignore[arg-type]
    d = theta.shape[0]

    for _ in range(steps):
        x = rng.standard_normal((batch_size, d), dtype=np.float64)
        yc = (x @ theta_c >= 0.0).astype(np.float64)
        probs = sigmoid(x @ theta)
        gradient = ((probs - yc) @ x) / batch_size
        theta -= learning_rate * gradient
    return theta.tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/logistic_delta")
    parser.add_argument("--dimension", type=int, default=2048)
    parser.add_argument("--horizon", type=float, default=0.0)
    parser.add_argument("--sgd-steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=0.0)
    parser.add_argument("--sft-learning-rate", type=float, default=0.01)
    parser.add_argument("--sft-steps", type=int, default=160)
    parser.add_argument("--pair-sweep-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    config = LogisticDeltaConfig(dimension=args.dimension, seed=args.seed)
    problem = make_problem(config)
    theta_star = list(problem["theta_star"])  # type: ignore[arg-type]
    theorem_ray_horizon = float(problem["kappa"]) / (4.0 * v_delta_norm_sq(problem))
    horizon = args.horizon if args.horizon > 0.0 else theorem_ray_horizon * math.sqrt(2.0 * math.pi)
    learning_rate = args.learning_rate if args.learning_rate > 0.0 else horizon / max(args.sgd_steps, 1)
    theta_delta_population = train_delta_population(problem, horizon)
    theta_delta = train_delta_sgd(
        problem,
        steps=args.sgd_steps,
        batch_size=args.batch_size,
        learning_rate=learning_rate,
        seed=args.seed + 100,
    )
    theta_reverse = train_delta_sgd(
        problem,
        steps=args.sgd_steps,
        batch_size=args.batch_size,
        learning_rate=learning_rate,
        seed=args.seed + 200,
        reverse=True,
    )
    theta_zero = train_delta_sgd(
        problem,
        steps=args.sgd_steps,
        batch_size=args.batch_size,
        learning_rate=learning_rate,
        seed=args.seed + 300,
        zero_delta=True,
    )
    theta_random = train_delta_sgd(
        problem,
        steps=args.sgd_steps,
        batch_size=args.batch_size,
        learning_rate=learning_rate,
        seed=args.seed + 325,
        random_delta=True,
    )
    theta_sft = train_chosen_label_sft(
        problem,
        steps=args.sft_steps,
        batch_size=args.batch_size,
        learning_rate=args.sft_learning_rate,
        seed=args.seed + 350,
    )
    theta_teacher_imitation_limit = list(problem["theta_c"])  # type: ignore[arg-type]
    pair_sweep = sample_teacher_pair_sweep(
        config,
        num_pairs=args.pair_sweep_size,
        seed=args.seed + 400,
    )

    artifact = {
        "config": vars(args),
        "effective_training": {
            "theorem_ray_horizon": theorem_ray_horizon,
            "population_horizon_with_sqrt_2pi": horizon,
            "delta_learning_rate": learning_rate,
        },
        "condition_c1_kappa": problem["kappa"],
        "condition_c1": problem["condition_c1"],
        "teacher_delta_cosine": problem["teacher_delta_cosine"],
        "pair_sweep": pair_sweep,
        "vectors": {
            "theta_star": theta_star,
            "theta_initial": problem["theta_0"],
            "theta_chosen_teacher": problem["theta_c"],
            "theta_rejected_teacher": problem["theta_r"],
            "theta_delta": theta_delta,
            "theta_delta_population": theta_delta_population,
            "theta_reverse_delta": theta_reverse,
            "theta_zero_delta": theta_zero,
            "theta_random_delta": theta_random,
            "theta_sft": theta_sft,
            "theta_teacher_imitation_limit": theta_teacher_imitation_limit,
        },
        "population_accuracies": {
            "initial_student": population_accuracy(list(problem["theta_0"]), theta_star),  # type: ignore[arg-type]
            "chosen_teacher": population_accuracy(list(problem["theta_c"]), theta_star),  # type: ignore[arg-type]
            "rejected_teacher": population_accuracy(list(problem["theta_r"]), theta_star),  # type: ignore[arg-type]
            "delta_learning": population_accuracy(theta_delta, theta_star),
            "delta_learning_population_reference": population_accuracy(theta_delta_population, theta_star),
            "reverse_delta": population_accuracy(theta_reverse, theta_star),
            "zero_delta": population_accuracy(theta_zero, theta_star),
            "random_delta": population_accuracy(theta_random, theta_star),
            "finite_step_sft_on_chosen": population_accuracy(theta_sft, theta_star),
            "sft_converged_on_chosen": population_accuracy(theta_teacher_imitation_limit, theta_star),
            "teacher_imitation_limit": population_accuracy(theta_teacher_imitation_limit, theta_star),
        },
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "artifacts.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (output_dir / "metadata.json").write_text(json.dumps({k: v for k, v in artifact.items() if k != "vectors"}, indent=2) + "\n")
    print(json.dumps({"population_accuracies": artifact["population_accuracies"], "pair_sweep": {k: v for k, v in pair_sweep.items() if k != "records"}}, indent=2))


if __name__ == "__main__":
    main()
