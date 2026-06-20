"""Shared data generation utilities for the logistic-regression delta task.

This module defines the problem instance only: a ground-truth separator,
an initially stronger student, and two weaker teachers with a quality gap.
It intentionally contains no training code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LogisticDeltaConfig:
    dimension: int = 2048
    student_alpha: float = 0.80
    chosen_alpha: float = 0.70
    rejected_alpha: float = 0.60
    seed: int = 7


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("zero vector cannot be normalized")
    return v / norm


def make_problem(config: LogisticDeltaConfig) -> dict[str, np.ndarray | float]:
    """Create a high-dimensional linearly separable delta-learning problem.

    Vectors are sampled until the paper's Condition C1 is positive. The
    teachers are individually weaker than the student, but the chosen teacher
    is stronger than the rejected teacher.
    """

    rng = np.random.default_rng(config.seed)
    d = config.dimension
    theta_star = np.zeros(d, dtype=np.float64)
    theta_star[0] = 1.0

    for _ in range(10_000):
        z0 = np.zeros(d, dtype=np.float64)
        zc = np.zeros(d, dtype=np.float64)
        zr = np.zeros(d, dtype=np.float64)
        z0[1:] = rng.normal(size=d - 1)
        zc[1:] = rng.normal(size=d - 1)
        zr[1:] = rng.normal(size=d - 1)
        z0 = _unit(z0)
        zc = _unit(zc)
        zr = _unit(zr)

        theta_0 = config.student_alpha * theta_star + np.sqrt(1 - config.student_alpha**2) * z0
        theta_c = config.chosen_alpha * theta_star + np.sqrt(1 - config.chosen_alpha**2) * zc
        theta_r = config.rejected_alpha * theta_star + np.sqrt(1 - config.rejected_alpha**2) * zr

        v_delta = theta_c - theta_r
        noise = np.dot(z0, v_delta - np.dot(v_delta, theta_star) * theta_star)
        kappa = (
            (config.chosen_alpha - config.rejected_alpha) * (1 - config.student_alpha**2)
            - config.student_alpha * noise
        )
        if kappa > 0:
            return {
                "theta_star": theta_star,
                "theta_0": theta_0,
                "theta_c": theta_c,
                "theta_r": theta_r,
                "kappa": float(kappa),
                "teacher_delta": float(config.chosen_alpha - config.rejected_alpha),
            }

    raise RuntimeError("failed to sample teacher pair satisfying Condition C1")


def sample_batch(
    rng: np.random.Generator,
    theta_star: np.ndarray,
    theta_c: np.ndarray,
    theta_r: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample Gaussian covariates and true/chosen/rejected pseudo-labels."""

    x = rng.normal(size=(batch_size, theta_star.shape[0])).astype(np.float64)
    y_star = (x @ theta_star >= 0).astype(np.float64)
    y_c = (x @ theta_c >= 0).astype(np.float64)
    y_r = (x @ theta_r >= 0).astype(np.float64)
    return x, y_star, y_c, y_r


def population_accuracy(theta: np.ndarray, theta_star: np.ndarray) -> float:
    """Population accuracy under isotropic Gaussian inputs, from Eq. 2."""

    cosine = float(np.dot(theta, theta_star) / (np.linalg.norm(theta) * np.linalg.norm(theta_star)))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    error = np.arccos(cosine) / np.pi
    return 1.0 - float(error)
