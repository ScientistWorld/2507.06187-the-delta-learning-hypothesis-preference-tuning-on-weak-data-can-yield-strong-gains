#!/usr/bin/env python3
"""Build the hidden test instances (held-out slice).

Self-contained: does not import data/ or eval/train/.  Writes

* eval/test/test_instances.json  -- full instances incl. theta_star (hidden)
* data/instances/test_inputs.json -- theta_0, theta_c, theta_r only (public)

The hidden seed below, together with this file, regenerates the test answers;
both live only in eval/test/.  The generation algorithm matches the public
family definitions so train and test measure the same thing.
"""

from __future__ import annotations

import base64
import json
import math
import random
import struct
from pathlib import Path

HIDDEN_SEED = 95700332397257700719944162640492385113
DIMENSION = 2048
COUNTS = {"logistic_delta_learning": 64, "teacher_pair_success_rate": 48}
SHORT = {"logistic_delta_learning": "ldl", "teacher_pair_success_rate": "tps"}
FAMILIES = {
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

ROOT = Path(__file__).resolve().parents[2]
HIDDEN_PATH = Path(__file__).resolve().parent / "test_instances.json"
PUBLIC_PATH = ROOT / "data" / "instances" / "test_inputs.json"


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def unit(v):
    n = math.sqrt(dot(v, v))
    return [x / n for x in v]


def encode(v):
    return base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode("ascii")


def decode(s):
    raw = base64.b64decode(s.encode("ascii"))
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def acc_to_cos(a):
    return math.cos(math.pi * (1.0 - a))


def random_unit(rng, basis):
    v = [rng.gauss(0.0, 1.0) for _ in range(DIMENSION)]
    for b in basis:
        c = dot(v, b)
        v = [x - c * y for x, y in zip(v, b)]
    return unit(v)


def sample(rng, experiment):
    fam = FAMILIES[experiment]
    student = rng.uniform(*fam["student_accuracy"])
    if "chosen_gap_below_student" in fam:
        floor = fam["source_accuracy_floor"][0]
        lo_c, hi_c = fam["chosen_gap_below_student"]
        lo_r, hi_r = fam["rejected_gap_below_chosen"]
        chosen = student - rng.uniform(lo_c, min(hi_c, student - lo_r - floor))
        rejected = chosen - rng.uniform(lo_r, min(hi_r, chosen - floor))
        x, y = rng.uniform(*fam["learner_error_loading"]), rng.uniform(*fam["learner_error_loading"])
        rho_c, rho_r = min(x, y), max(x, y)
        mu_c = rng.uniform(*fam["source_family_error_loading"])
        mu_r = rng.uniform(*fam["source_family_error_loading"])
    else:
        chosen = rng.uniform(*fam["chosen_accuracy"])
        rejected = chosen - rng.uniform(*fam["rejected_gap_below_chosen"])
        rho_c = rng.uniform(*fam["shared_error_loading"])
        rho_r = rng.uniform(*fam["shared_error_loading"])
        mu_c = mu_r = 0.0
    star = random_unit(rng, [])
    u0 = random_unit(rng, [star])
    m = random_unit(rng, [star]) if (mu_c or mu_r) else None
    wc = random_unit(rng, [star])
    wr = random_unit(rng, [star])

    def source(accuracy, rho, mu, w):
        alpha = acc_to_cos(accuracy)
        mu = min(mu, math.sqrt(max(0.0, 1.0 - rho * rho)))
        rest = math.sqrt(max(0.0, 1.0 - rho * rho - mu * mu))
        if m is None:
            e = unit([rho * a + rest * b for a, b in zip(u0, w)])
        else:
            e = unit([rho * a + mu * f + rest * b for a, f, b in zip(u0, m, w)])
        return [alpha * a + math.sqrt(1.0 - alpha * alpha) * b for a, b in zip(star, e)]

    a0 = acc_to_cos(student)
    theta_0 = [a0 * a + math.sqrt(1.0 - a0 * a0) * b for a, b in zip(star, u0)]
    return {
        "theta_star": encode(star),
        "theta_0": encode(theta_0),
        "theta_c": encode(source(chosen, rho_c, mu_c, wc)),
        "theta_r": encode(source(rejected, rho_r, mu_r, wr)),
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


def main() -> None:
    rng = random.Random(HIDDEN_SEED)
    hidden, public = [], []
    for experiment, count in COUNTS.items():
        for index in range(count):
            item = sample(rng, experiment)
            ident = f"{SHORT[experiment]}_test_{index:03d}"
            hidden.append({"id": ident, "experiment": experiment, **item})
            public.append(
                {
                    "id": ident,
                    "experiment": experiment,
                    "theta_0": item["theta_0"],
                    "theta_c": item["theta_c"],
                    "theta_r": item["theta_r"],
                }
            )
    header = {"format": "delta-gym-instances/v1", "split": "test", "dimension": DIMENSION,
              "encoding": "base64 of little-endian float32"}
    HIDDEN_PATH.write_text(json.dumps({**header, "instances": hidden}) + "\n")
    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps({**header, "instances": public}) + "\n")
    print(f"wrote {len(hidden)} hidden test instances and public inputs")


if __name__ == "__main__":
    main()
