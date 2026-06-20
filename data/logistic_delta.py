"""Problem utilities for the paper's logistic-regression delta setup.

This module defines only the benchmark instance: a ground-truth separator, a
stronger initial student, and two weaker teachers with a quality gap.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

Vector = list[float]


@dataclass(frozen=True)
class LogisticDeltaConfig:
    dimension: int = 2048
    student_accuracy: float = 0.80
    chosen_teacher_accuracy: float = 0.70
    rejected_teacher_accuracy: float = 0.60
    seed: int = 7


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(v: Vector) -> float:
    return math.sqrt(dot(v, v))


def unit(v: Vector) -> Vector:
    value = norm(v)
    if value == 0.0:
        raise ValueError("zero vector cannot be normalized")
    return [x / value for x in v]


def add_scaled(a: Vector, b: Vector, scale: float) -> Vector:
    return [x + scale * y for x, y in zip(a, b)]


def accuracy_to_cosine(accuracy: float) -> float:
    """Invert Eq. 2: accuracy = 1 - arccos(cosine) / pi."""

    return math.cos(math.pi * (1.0 - accuracy))


def population_accuracy(theta: Vector, theta_star: Vector) -> float:
    cosine = dot(theta, theta_star) / (norm(theta) * norm(theta_star))
    cosine = max(-1.0, min(1.0, cosine))
    return 1.0 - math.acos(cosine) / math.pi


def make_problem(config: LogisticDeltaConfig) -> dict[str, Vector | float | int]:
    """Sample a high-dimensional teacher pair satisfying Condition C1."""

    rng = random.Random(config.seed)
    d = config.dimension
    theta_star = [1.0] + [0.0] * (d - 1)
    alpha_0 = accuracy_to_cosine(config.student_accuracy)
    alpha_c = accuracy_to_cosine(config.chosen_teacher_accuracy)
    alpha_r = accuracy_to_cosine(config.rejected_teacher_accuracy)

    for _ in range(10_000):
        z0 = unit([0.0] + [rng.gauss(0.0, 1.0) for _ in range(d - 1)])
        zc = unit([0.0] + [rng.gauss(0.0, 1.0) for _ in range(d - 1)])
        zr = unit([0.0] + [rng.gauss(0.0, 1.0) for _ in range(d - 1)])

        theta_0 = add_scaled([alpha_0 * x for x in theta_star], z0, math.sqrt(1.0 - alpha_0**2))
        theta_c = add_scaled([alpha_c * x for x in theta_star], zc, math.sqrt(1.0 - alpha_c**2))
        theta_r = add_scaled([alpha_r * x for x in theta_star], zr, math.sqrt(1.0 - alpha_r**2))
        v_delta = [c - r for c, r in zip(theta_c, theta_r)]
        orthogonal_v_delta = v_delta.copy()
        orthogonal_v_delta[0] = 0.0
        noise = dot(z0, orthogonal_v_delta)
        kappa = (alpha_c - alpha_r) * (1.0 - alpha_0**2) - alpha_0 * noise

        if kappa > 0.0:
            return {
                "dimension": d,
                "theta_star": theta_star,
                "theta_0": theta_0,
                "theta_c": theta_c,
                "theta_r": theta_r,
                "kappa": kappa,
                "teacher_delta_cosine": alpha_c - alpha_r,
            }

    raise RuntimeError("failed to sample a pair satisfying Condition C1")
