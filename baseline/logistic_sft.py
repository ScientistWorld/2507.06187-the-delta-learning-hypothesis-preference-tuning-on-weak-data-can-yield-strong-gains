#!/usr/bin/env python3
"""Supervised fine-tuning on the chosen weak source's pseudo-labels.

The paper's comparison to preference tuning: train the student with the
ordinary logistic loss on (x, y_c) only.  Same optimizer budget as the
reference delta run: identical steps, batch size and per-experiment learning
rate (Theorem 6.1 horizon estimated on the train split).

Writes checkpoints/<name>/outputs_train.json and outputs_test.json.  Results
are appended per instance to partial files so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.logistic_delta import EXPERIMENTS, INSTANCE_DIR, load_split  # noqa: E402

CODE_VERSION = "delta-gym-sft/v3"


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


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
    theta_c = unit(inst["theta_c"]).astype(np.float32)
    for _ in range(steps):
        x = rng.standard_normal((batch_size, theta.shape[0]), dtype=np.float32)
        y_c = (x @ theta_c >= 0.0).astype(np.float32)
        residual = sigmoid(x @ theta.astype(np.float32)) - y_c
        theta -= learning_rate * (residual @ x).astype(np.float64) / batch_size
    return theta


def run_split(out_dir: Path, split: str, instances: list[dict], solve, config_key: str) -> None:
    partial = out_dir / f"partial_{split}.jsonl"
    done: dict[str, list[float]] = {}
    if partial.exists():
        lines = partial.read_text().splitlines()
        try:
            header_ok = bool(lines) and json.loads(lines[0]).get("config") == config_key
        except json.JSONDecodeError:
            header_ok = False
        if header_ok:
            for line in lines[1:]:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    break
                done[record["id"]] = record["theta"]
    with partial.open("w") as fh:
        fh.write(json.dumps({"config": config_key}) + "\n")
        for ident, theta in done.items():
            fh.write(json.dumps({"id": ident, "theta": theta}) + "\n")
    with partial.open("a") as fh:
        for inst in instances:
            if inst["id"] in done:
                continue
            done[inst["id"]] = solve(inst).tolist()
            fh.write(json.dumps({"id": inst["id"], "theta": done[inst["id"]]}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    outputs = {inst["id"]: done[inst["id"]] for inst in instances}
    (out_dir / f"outputs_{split}.json").write_text(
        json.dumps({"format": "delta-gym-outputs/v1", "split": split, "outputs": outputs}) + "\n"
    )
    partial.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="finite_step_sft_on_chosen")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-root", default="checkpoints")
    args = parser.parse_args()

    out_dir = Path(args.output_root) / args.name
    digest = hashlib.sha256(b"".join((INSTANCE_DIR / n).read_bytes() for n in ("train.json", "test_inputs.json"))).hexdigest()[:16]
    config_key = json.dumps({"code": CODE_VERSION, "instances": digest, **{k: v for k, v in vars(args).items() if k != "output_root"}}, sort_keys=True)
    meta_path = out_dir / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()).get("config_key") == config_key \
            and all((out_dir / f"outputs_{s}.json").exists() for s in ("train", "test")):
        print(f"[{args.name}] up to date; skipping", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in ["metadata.json", "outputs_train.json", "outputs_test.json"]:
        (out_dir / stale).unlink(missing_ok=True)

    def arrays(i: dict) -> dict:
        return {**i, **{k: np.asarray(i[k], dtype=np.float64) for k in ("theta_star", "theta_0", "theta_c", "theta_r") if k in i}}

    train = [arrays(i) for i in load_split("train")]
    test = [arrays(i) for i in load_split("test")]
    lr = {}
    for e in EXPERIMENTS:
        rows = [i for i in train if i["experiment"] == e]
        lr[e] = (sum(theorem_ray_horizon(i) for i in rows) / len(rows)) * math.sqrt(2.0 * math.pi) / args.steps

    def solve(inst: dict) -> np.ndarray:
        return train_sft(inst, learning_rate=lr[inst["experiment"]], steps=args.steps, batch_size=args.batch_size, seed=args.seed)

    for split, instances in (("train", train), ("test", test)):
        run_split(out_dir, split, instances, solve, config_key)
    meta = {"config": vars(args), "config_key": config_key, "learning_rate_per_experiment": lr}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"learning_rate_per_experiment": lr}, indent=2))


if __name__ == "__main__":
    main()
