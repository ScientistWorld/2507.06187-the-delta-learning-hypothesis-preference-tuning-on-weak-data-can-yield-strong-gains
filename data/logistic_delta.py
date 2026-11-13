"""Problem utilities for the weak-supervision linear-classification benchmark.

The benchmark is the paper's Section 6 setting: inputs x ~ N(0, I_d), labels
y* = 1{<theta_star, x> >= 0}, an initial student theta_0, and two weak
pseudo-labelling sources ("chosen" theta_c and "rejected" theta_r) that are
both less accurate than the student, with the chosen source more accurate than
the rejected one.  Population 0-1 accuracy of any linear classifier is
analytic: accuracy = 1 - arccos(cos(theta, theta_star)) / pi.

Every problem instance has its own random dense theta_star.  This module holds
only public, method-agnostic pieces:

* the two instance families (their parameter ranges are public),
* the vector encoding used by the instance files,
* a loader for the instance files in ``data/instances/``,
* small helpers (accuracy <-> cosine, population accuracy, Condition C1).

Train instances (``data/instances/train.json``) include theta_star so methods
can be developed and tuned.  Test inputs (``data/instances/test_inputs.json``)
contain only theta_0, theta_c and theta_r; their ground truth is held by the
hidden evaluator.
"""

from __future__ import annotations

import base64
import json
import math
import random
import struct
from pathlib import Path

DIMENSION = 2048
INSTANCE_DIR = Path(__file__).resolve().parent / "instances"
EXPERIMENTS = ("logistic_delta_learning", "teacher_pair_success_rate")

# Public instance families.  Accuracies are population 0-1 accuracies.
#
# logistic_delta_learning: "same-family" weak sources.  Strengths vary widely
#   (learner 70-92%, each source 3-20 points below the next, no source below
#   55%).  Each source's error mixes (i) the learner's own error direction,
#   with an unknown loading -- the worse source carries at least as much of it
#   as the better one -- (ii) an error direction shared by the two sources
#   only, with an unknown loading per source, and (iii) its own random error.
#   Because the loadings and strengths are unknown and broad, neither
#   imitating the sources, moving away from both, nor solving for the ground
#   truth from assumed strengths is reliable; the better-minus-worse delta is.
# teacher_pair_success_rate: weak sources whose error directions are drawn
#   uniformly at random (independent of the student's error), as in the
#   paper's random-teacher-pair corollary, with strengths around 80/70/60.
FAMILIES: dict[str, dict[str, tuple[float, float]]] = {
    "logistic_delta_learning": {
        "student_accuracy": (0.70, 0.92),
        "chosen_gap_below_student": (0.03, 0.20),
        "rejected_gap_below_chosen": (0.03, 0.20),
        "source_accuracy_floor": (0.55, 0.55),
        "learner_error_loading": (0.25, 0.85),
        "source_family_error_loading": (0.0, 0.7),
    },
    "teacher_pair_success_rate": {
        "student_accuracy": (0.775, 0.825),
        "chosen_accuracy": (0.65, 0.75),
        "rejected_gap_below_chosen": (0.05, 0.15),
        "shared_error_loading": (0.0, 0.0),
    },
}

Vector = list[float]


# ----------------------------------------------------------------------------
# Small numeric helpers
# ----------------------------------------------------------------------------

def dot(a: Vector, b: Vector) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def norm(v: Vector) -> float:
    return math.sqrt(dot(v, v))


def unit(v: Vector) -> Vector:
    value = norm(v)
    if value == 0.0:
        raise ValueError("zero vector cannot be normalized")
    return [x / value for x in v]


def accuracy_to_cosine(accuracy: float) -> float:
    """Invert accuracy = 1 - arccos(cosine) / pi."""

    return math.cos(math.pi * (1.0 - accuracy))


def population_accuracy(theta: Vector, theta_star: Vector) -> float:
    cosine = dot(theta, theta_star) / (norm(theta) * norm(theta_star))
    cosine = max(-1.0, min(1.0, cosine))
    return 1.0 - math.acos(cosine) / math.pi


def condition_c1_kappa(theta_0: Vector, theta_c: Vector, theta_r: Vector, theta_star: Vector) -> float:
    """Condition C1 margin kappa of Theorem 6.1 (all vectors normalized)."""

    s = unit(theta_star)
    t0, tc, tr = unit(theta_0), unit(theta_c), unit(theta_r)
    a0, ac, ar = dot(t0, s), dot(tc, s), dot(tr, s)
    v_delta = [c - r for c, r in zip(tc, tr)]
    t0_perp = [x - a0 * y for x, y in zip(t0, s)]
    v_perp = [x - (ac - ar) * y for x, y in zip(v_delta, s)]
    return (ac - ar) * (1.0 - a0 * a0) - a0 * dot(t0_perp, v_perp)


# ----------------------------------------------------------------------------
# Vector encoding (little-endian float32, base64)
# ----------------------------------------------------------------------------

def encode_vector(vector: Vector) -> str:
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


def decode_vector(text: str) -> Vector:
    raw = base64.b64decode(text.encode("ascii"))
    if len(raw) % 4:
        raise ValueError("encoded vector length is not a multiple of 4 bytes")
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def float32_round(vector: Vector) -> Vector:
    return decode_vector(encode_vector(vector))


# ----------------------------------------------------------------------------
# Instance generation (public algorithm; the train split uses a public seed)
# ----------------------------------------------------------------------------

def _orthonormal_random(rng: random.Random, dimension: int, basis: list[Vector]) -> Vector:
    v = [rng.gauss(0.0, 1.0) for _ in range(dimension)]
    for b in basis:
        c = dot(v, b)
        v = [x - c * y for x, y in zip(v, b)]
    return unit(v)


def sample_instance(rng: random.Random, experiment: str, dimension: int = DIMENSION) -> dict:
    """Sample one instance of ``experiment``'s family.

    theta_star is a uniformly random unit vector.  The student is
    alpha_0 * theta_star + sqrt(1 - alpha_0^2) * u_0 with a random error
    direction u_0 orthogonal to theta_star.  Each weak source t in {c, r} is
    alpha_t * theta_star + sqrt(1 - alpha_t^2) * e_t where e_t is the unit
    vector along rho_t * u_0 + mu_t * m + sqrt(1 - rho_t^2 - mu_t^2) * w_t:
    u_0 is the student's error direction, m an error direction shared by the
    two sources only, and w_t the source's own error; m and w_t are uniformly
    random orthogonal to theta_star.  rho_t = mu_t = 0 gives the
    uniform-on-the-cone sampling of the paper's Corollary 6.2.
    """

    family = FAMILIES[experiment]
    student = rng.uniform(*family["student_accuracy"])
    if "chosen_gap_below_student" in family:
        floor = family["source_accuracy_floor"][0]
        lo_c, hi_c = family["chosen_gap_below_student"]
        lo_r, hi_r = family["rejected_gap_below_chosen"]
        chosen = student - rng.uniform(lo_c, min(hi_c, student - lo_r - floor))
        rejected = chosen - rng.uniform(lo_r, min(hi_r, chosen - floor))
        x, y = rng.uniform(*family["learner_error_loading"]), rng.uniform(*family["learner_error_loading"])
        rho_c, rho_r = min(x, y), max(x, y)  # the worse source shares at least as much
        mu_c = rng.uniform(*family["source_family_error_loading"])
        mu_r = rng.uniform(*family["source_family_error_loading"])
    else:
        chosen = rng.uniform(*family["chosen_accuracy"])
        rejected = chosen - rng.uniform(*family["rejected_gap_below_chosen"])
        rho_c = rng.uniform(*family["shared_error_loading"])
        rho_r = rng.uniform(*family["shared_error_loading"])
        mu_c = mu_r = 0.0

    theta_star = _orthonormal_random(rng, dimension, [])
    u_0 = _orthonormal_random(rng, dimension, [theta_star])
    m = _orthonormal_random(rng, dimension, [theta_star]) if (mu_c or mu_r) else None
    w_c = _orthonormal_random(rng, dimension, [theta_star])
    w_r = _orthonormal_random(rng, dimension, [theta_star])

    def source(accuracy: float, rho: float, mu: float, w: Vector) -> Vector:
        alpha = accuracy_to_cosine(accuracy)
        mu = min(mu, math.sqrt(max(0.0, 1.0 - rho * rho)))
        rest = math.sqrt(max(0.0, 1.0 - rho * rho - mu * mu))
        if m is None:
            e = unit([rho * a + rest * b for a, b in zip(u_0, w)])
        else:
            e = unit([rho * a + mu * f + rest * b for a, f, b in zip(u_0, m, w)])
        return [alpha * a + math.sqrt(1.0 - alpha * alpha) * b for a, b in zip(theta_star, e)]

    alpha_0 = accuracy_to_cosine(student)
    theta_0 = [alpha_0 * a + math.sqrt(1.0 - alpha_0 * alpha_0) * b for a, b in zip(theta_star, u_0)]
    return {
        "experiment": experiment,
        "theta_star": float32_round(theta_star),
        "theta_0": float32_round(theta_0),
        "theta_c": float32_round(source(chosen, rho_c, mu_c, w_c)),
        "theta_r": float32_round(source(rejected, rho_r, mu_r, w_r)),
        "sampled": {
            "student_accuracy": student,
            "chosen_accuracy": chosen,
            "rejected_accuracy": rejected,
            "chosen_learner_error_loading": rho_c,
            "rejected_learner_error_loading": rho_r,
            "chosen_source_family_error_loading": mu_c,
            "rejected_source_family_error_loading": mu_r,
        },
    }


# ----------------------------------------------------------------------------
# Loading instance files
# ----------------------------------------------------------------------------

def load_split(split: str, path: str | Path | None = None) -> list[dict]:
    """Load instances for ``split`` ("train" or "test").

    Returns a list of dicts with keys ``id``, ``experiment``, ``theta_0``,
    ``theta_c``, ``theta_r`` (lists of floats) and, for train only,
    ``theta_star`` and ``sampled`` (the instance's true strengths).
    """

    if path is None:
        name = {"train": "train.json", "test": "test_inputs.json"}[split]
        path = INSTANCE_DIR / name
    raw = json.loads(Path(path).read_text())
    instances = []
    for item in raw["instances"]:
        inst = {
            "id": item["id"],
            "experiment": item["experiment"],
            "theta_0": decode_vector(item["theta_0"]),
            "theta_c": decode_vector(item["theta_c"]),
            "theta_r": decode_vector(item["theta_r"]),
        }
        if "theta_star" in item:
            inst["theta_star"] = decode_vector(item["theta_star"])
            inst["sampled"] = item.get("sampled", {})
        instances.append(inst)
    return instances
