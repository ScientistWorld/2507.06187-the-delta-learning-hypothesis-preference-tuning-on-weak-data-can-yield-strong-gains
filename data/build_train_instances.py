#!/usr/bin/env python3
"""Regenerate the visible train instances in data/instances/train.json.

Uses only the Python standard library and a public seed, so the file is fully
reproducible.  Train instances include theta_star; they are for development
and hyperparameter selection.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.logistic_delta import DIMENSION, INSTANCE_DIR, encode_vector, sample_instance  # noqa: E402

TRAIN_SEED = 2507061870
COUNTS = {"logistic_delta_learning": 16, "teacher_pair_success_rate": 24}
SHORT = {"logistic_delta_learning": "ldl", "teacher_pair_success_rate": "tps"}


def main() -> None:
    rng = random.Random(TRAIN_SEED)
    instances = []
    for experiment, count in COUNTS.items():
        for index in range(count):
            inst = sample_instance(rng, experiment, DIMENSION)
            instances.append(
                {
                    "id": f"{SHORT[experiment]}_train_{index:03d}",
                    "experiment": experiment,
                    "theta_star": encode_vector(inst["theta_star"]),
                    "theta_0": encode_vector(inst["theta_0"]),
                    "theta_c": encode_vector(inst["theta_c"]),
                    "theta_r": encode_vector(inst["theta_r"]),
                    "sampled": inst["sampled"],
                }
            )
    payload = {
        "format": "delta-gym-instances/v1",
        "split": "train",
        "dimension": DIMENSION,
        "encoding": "base64 of little-endian float32",
        "seed": TRAIN_SEED,
        "instances": instances,
    }
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    (INSTANCE_DIR / "train.json").write_text(json.dumps(payload) + "\n")
    print(f"wrote {len(instances)} train instances to {INSTANCE_DIR / 'train.json'}")


if __name__ == "__main__":
    main()
