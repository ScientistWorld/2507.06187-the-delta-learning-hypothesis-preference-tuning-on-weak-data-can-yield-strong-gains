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


def vector_for_accuracy(theta_star: Vector, alpha: float, orthogonal_unit: Vector) -> Vector:
    """Build a unit vector with cosine `alpha` against `theta_star`."""

    return add_scaled([alpha * x for x in theta_star], orthogonal_unit, math.sqrt(1.0 - alpha**2))


def sample_orthogonal_unit(rng: random.Random, dimension: int) -> Vector:
    """Sample a unit vector in the hyperplane orthogonal to theta_star=e_1."""

    return unit([0.0] + [rng.gauss(0.0, 1.0) for _ in range(dimension - 1)])


def condition_c1_kappa(theta_0: Vector, theta_c: Vector, theta_r: Vector, theta_star: Vector) -> float:
    """Compute Condition C1's kappa for unit-norm student and teachers."""

    alpha_0 = dot(theta_0, theta_star) / norm(theta_0)
    alpha_c = dot(theta_c, theta_star) / norm(theta_c)
    alpha_r = dot(theta_r, theta_star) / norm(theta_r)
    theta_0_unit = unit(theta_0)
    theta_c_unit = unit(theta_c)
    theta_r_unit = unit(theta_r)
    v_delta = [c - r for c, r in zip(theta_c_unit, theta_r_unit)]
    theta0_orth = [a - alpha_0 * b for a, b in zip(theta_0_unit, theta_star)]
    v_orth = [a - (alpha_c - alpha_r) * b for a, b in zip(v_delta, theta_star)]
    noise = dot(theta0_orth, v_orth)
    return (alpha_c - alpha_r) * (1.0 - alpha_0**2) - alpha_0 * noise


def population_accuracy(theta: Vector, theta_star: Vector) -> float:
    cosine = dot(theta, theta_star) / (norm(theta) * norm(theta_star))
    cosine = max(-1.0, min(1.0, cosine))
    return 1.0 - math.acos(cosine) / math.pi


def make_problem(config: LogisticDeltaConfig) -> dict[str, Vector | float | int | bool]:
    """Sample one high-dimensional weak-teacher problem instance.

    The paper's theorem is conditional on Condition C1, but the benchmark
    should not silently resample until C1 holds. The default seed is chosen
    because the first random 80/70/60 instance already satisfies C1; alternate
    seeds expose the signed condition value in the artifact.
    """

    rng = random.Random(config.seed)
    d = config.dimension
    theta_star = [1.0] + [0.0] * (d - 1)
    alpha_0 = accuracy_to_cosine(config.student_accuracy)
    alpha_c = accuracy_to_cosine(config.chosen_teacher_accuracy)
    alpha_r = accuracy_to_cosine(config.rejected_teacher_accuracy)

    theta_0 = vector_for_accuracy(theta_star, alpha_0, sample_orthogonal_unit(rng, d))
    theta_c = vector_for_accuracy(theta_star, alpha_c, sample_orthogonal_unit(rng, d))
    theta_r = vector_for_accuracy(theta_star, alpha_r, sample_orthogonal_unit(rng, d))
    kappa = condition_c1_kappa(theta_0, theta_c, theta_r, theta_star)
    return {
        "dimension": d,
        "theta_star": theta_star,
        "theta_0": theta_0,
        "theta_c": theta_c,
        "theta_r": theta_r,
        "kappa": kappa,
        "condition_c1": kappa > 0.0,
        "teacher_delta_cosine": alpha_c - alpha_r,
    }
