#!/usr/bin/env python3
"""Supervised fine-tuning on the chosen weak source's pseudo-labels.

The paper's comparison to preference tuning: train the student with the
ordinary logistic loss on (x, y_c) only.  Same optimizer budget as the
reference delta run: identical steps, batch size and per-experiment learning
rate (Theorem 6.1 horizon estimated on the train split).

Writes checkpoints/<name>/outputs_train.json and outputs_test.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.logistic_delta import EXPERIMENTS, load_split  # noqa: E402


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def theorem_ray_horizon(inst: dict) -> float:
    s, t0 = unit(inst["theta_star"]), unit(inst["theta_0"])
    tc, tr = unit(inst["theta_c"]), unit(inst["theta_r"])
    a0, ac, ar = float(t0 @ s), float(tc @ s), float(tr @ s)
    v = tc - tr
    kappa = (ac - ar) * (1.0 - a0 * a0) - a0 * float((t0 - a0 * s) @ (v - (ac - ar) * s))
    return kappa * float(np.linalg.norm(inst["theta_0"])) / (4.0 * float(v @ v))


def train_sft(inst: dict, *, learning_rate: float, steps: int, batch_size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(inst["id"].encode()), 350]))
    theta = inst["theta_0"].copy()
    theta_c = unit(inst["theta_c"])
    for _ in range(steps):
        x = rng.standard_normal((batch_size, theta.shape[0]))
        y_c = (x @ theta_c >= 0.0).astype(np.float64)
        theta -= learning_rate * ((sigmoid(x @ theta) - y_c) @ x) / batch_size
    return theta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="finite_step_sft_on_chosen")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-root", default="checkpoints")
    args = parser.parse_args()

    def arrays(i: dict) -> dict:
        return {**i, **{k: np.asarray(i[k], dtype=np.float64) for k in ("theta_star", "theta_0", "theta_c", "theta_r") if k in i}}

    train = [arrays(i) for i in load_split("train")]
    test = [arrays(i) for i in load_split("test")]
    lr = {}
    for e in EXPERIMENTS:
        rows = [i for i in train if i["experiment"] == e]
        lr[e] = (sum(theorem_ray_horizon(i) for i in rows) / len(rows)) * math.sqrt(2.0 * math.pi) / args.steps

    out_dir = Path(args.output_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, instances in (("train", train), ("test", test)):
        outputs = {
            i["id"]: train_sft(i, learning_rate=lr[i["experiment"]], steps=args.steps, batch_size=args.batch_size, seed=args.seed).tolist()
            for i in instances
        }
        (out_dir / f"outputs_{split}.json").write_text(
            json.dumps({"format": "delta-gym-outputs/v1", "split": split, "outputs": outputs}) + "\n"
        )
    (out_dir / "metadata.json").write_text(json.dumps({"config": vars(args), "learning_rate_per_experiment": lr}, indent=2) + "\n")
    print(json.dumps({"learning_rate_per_experiment": lr}, indent=2))


if __name__ == "__main__":
    main()
