#!/usr/bin/env python3
"""The paper's Section 6 delta learning, run on every benchmark instance.

For one preference pair (x, y_c, y_r) with y_t = 1{<theta_t, x> >= 0}, the
naive preference loss of Eq. 7, L = -(log p(y_c|x) - log p(y_r|x)) with
p(y=1|x) = sigmoid(<theta, x>), has gradient

    grad_theta L = -(y_c - y_r) x,

so mini-batch SGD (Eq. 6) on fresh Gaussian covariates moves the student along
the empirical label-delta direction.  In expectation (Prop. F.1) each step moves
along (theta_c/|theta_c| - theta_r/|theta_r|) / sqrt(2 pi), i.e. along the
population ray l(lambda) = theta_0 + lambda * v_delta of Eq. 14.

Training length follows Theorem 6.1: eta * T = kappa |theta_0| / (4 |v_delta|^2),
with kappa the Condition C1 margin.  kappa needs theta_star, which is only known
on the visible train split, so the horizon is estimated once per experiment as
the mean theorem horizon over the train instances of that experiment and then
applied to every instance (train and test).  ``--horizon-rule tuned`` instead
selects the horizon that maximizes the mean train gain of the population ray
while keeping a fraction ``--tuned-min-improved`` (default all) of the train
instances improved.

Variants (the paper's controls use the same code path):
  delta       SGD on chosen-over-rejected pairs (the paper's method)
  population  exact population ray at the same horizon (Eq. 13-14)
  reverse     SGD preferring the rejected source (negative-delta control)
  zero        both sources identical (zero-delta control): every pair ties,
              so the naive preference gradient is identically zero
  random      random preference direction per pair (random-delta control)

Writes checkpoints/<name>/outputs_train.json, outputs_test.json and
metadata.json.  The evaluator reads only the ``outputs`` mapping.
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

VARIANT_CODES = {"delta": 1, "population": 2, "reverse": 3, "zero": 4, "random": 5}
CODE_VERSION = "delta-gym-method/v3"
IMPROVEMENT_TOLERANCE = 1e-6


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def accuracy(theta: np.ndarray, theta_star: np.ndarray) -> float:
    c = float(np.dot(unit(theta), unit(theta_star)))
    return 1.0 - math.acos(max(-1.0, min(1.0, c))) / math.pi


def as_arrays(inst: dict) -> dict:
    out = dict(inst)
    for key in ("theta_star", "theta_0", "theta_c", "theta_r"):
        if key in inst:
            out[key] = np.asarray(inst[key], dtype=np.float64)
    return out


def v_delta(inst: dict) -> np.ndarray:
    return unit(inst["theta_c"]) - unit(inst["theta_r"])


def theorem_ray_horizon(inst: dict) -> float:
    """eta*T of Theorem 6.1 for one train instance (needs theta_star)."""

    s = unit(inst["theta_star"])
    t0 = unit(inst["theta_0"])
    tc, tr = unit(inst["theta_c"]), unit(inst["theta_r"])
    a0, ac, ar = float(t0 @ s), float(tc @ s), float(tr @ s)
    v = tc - tr
    kappa = (ac - ar) * (1.0 - a0 * a0) - a0 * float((t0 - a0 * s) @ (v - (ac - ar) * s))
    return kappa * float(np.linalg.norm(inst["theta_0"])) / (4.0 * float(v @ v))


def tuned_ray_horizon(train: list[dict], min_improved: float = 1.0) -> float:
    """Horizon maximizing mean train gain of the population ray, keeping at least
    ``min_improved`` of the train instances improved (default: every one)."""

    grid = [0.005 * k for k in range(1, 121)]
    best, best_gain, fallback, fallback_gain = None, -math.inf, grid[0], -math.inf
    for lam in grid:
        gains = [accuracy(i["theta_0"] + lam * v_delta(i), i["theta_star"]) - accuracy(i["theta_0"], i["theta_star"]) for i in train]
        mean_gain = sum(gains) / len(gains)
        rate = sum(g > IMPROVEMENT_TOLERANCE for g in gains) / len(gains)
        if mean_gain > fallback_gain:
            fallback, fallback_gain = lam, mean_gain
        if rate >= min_improved and mean_gain > best_gain:
            best, best_gain = lam, mean_gain
    return best if best is not None else fallback


def instance_files_digest() -> str:
    h = hashlib.sha256()
    for name in ("train.json", "test_inputs.json"):
        h.update((INSTANCE_DIR / name).read_bytes())
    return h.hexdigest()[:16]


def instance_seed(seed: int, ident: str, variant: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(ident.encode()), VARIANT_CODES[variant]]))


def train_instance(inst: dict, *, variant: str, ray_horizon: float, steps: int, batch_size: int, seed: int) -> np.ndarray:
    theta = inst["theta_0"].copy()
    if variant == "zero":
        return theta
    if variant == "population":
        return theta + ray_horizon * v_delta(inst)

    rng = instance_seed(seed, inst["id"], variant)
    # Inputs are sampled and multiplied in float32 for speed; the student is
    # accumulated in float64.
    theta_c = unit(inst["theta_c"]).astype(np.float32)
    theta_r = unit(inst["theta_r"]).astype(np.float32)
    learning_rate = ray_horizon * math.sqrt(2.0 * math.pi) / steps
    d = theta.shape[0]
    for _ in range(steps):
        x = rng.standard_normal((batch_size, d), dtype=np.float32)
        if variant == "random":
            label_delta = 2.0 * rng.integers(0, 2, size=batch_size).astype(np.float32) - 1.0
        else:
            label_delta = (x @ theta_c >= 0.0).astype(np.float32) - (x @ theta_r >= 0.0).astype(np.float32)
            if variant == "reverse":
                label_delta = -label_delta
        theta += learning_rate * (label_delta @ x).astype(np.float64) / batch_size
    return theta


def run_split(out_dir: Path, split: str, instances: list[dict], solve, config_key: str) -> dict:
    """Train every instance of a split, appending each result to a partial file so an
    interrupted run resumes where it stopped; writes outputs_<split>.json at the end."""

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
    with partial.open("w") as fh:  # rewrite only the intact records
        fh.write(json.dumps({"config": config_key}) + "\n")
        for ident, theta in done.items():
            fh.write(json.dumps({"id": ident, "theta": theta}) + "\n")
    if done:
        print(f"[{out_dir.name}] resuming {split}: {len(done)}/{len(instances)} instances cached", flush=True)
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
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="delta_learning")
    parser.add_argument("--variant", choices=sorted(VARIANT_CODES), default="delta")
    parser.add_argument("--horizon-rule", choices=["theorem", "tuned"], default="theorem")
    parser.add_argument("--horizon-scale", type=float, default=1.0)
    parser.add_argument("--tuned-min-improved", type=float, default=1.0,
                        help="With --horizon-rule tuned: fraction of train instances that must improve.")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-root", default="checkpoints")
    parser.add_argument("--splits", nargs="+", choices=["train", "test"], default=["train", "test"])
    args = parser.parse_args()

    out_dir = Path(args.output_root) / args.name
    config = {k: v for k, v in vars(args).items() if k != "output_root"}
    config_key = json.dumps({"code": CODE_VERSION, "instances": instance_files_digest(), **config}, sort_keys=True)
    meta_path = out_dir / "metadata.json"
    if meta_path.exists() and all((out_dir / f"outputs_{s}.json").exists() for s in args.splits):
        if json.loads(meta_path.read_text()).get("config_key") == config_key:
            print(f"[{args.name}] up to date; skipping", flush=True)
            return
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in ["metadata.json", "outputs_train.json", "outputs_test.json"]:
        (out_dir / stale).unlink(missing_ok=True)

    train = [as_arrays(i) for i in load_split("train")]
    test = [as_arrays(i) for i in load_split("test")]

    horizons: dict[str, float] = {}
    for experiment in EXPERIMENTS:
        exp_train = [i for i in train if i["experiment"] == experiment]
        if args.horizon_rule == "theorem":
            lam = sum(theorem_ray_horizon(i) for i in exp_train) / len(exp_train)
        else:
            lam = tuned_ray_horizon(exp_train, args.tuned_min_improved)
        horizons[experiment] = lam * args.horizon_scale

    def solve(inst: dict) -> np.ndarray:
        return train_instance(
            inst,
            variant=args.variant,
            ray_horizon=horizons[inst["experiment"]],
            steps=args.steps,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    train_gains: dict[str, list[float]] = {e: [] for e in EXPERIMENTS}
    for split, instances in (("train", train), ("test", test)):
        if split not in args.splits:
            continue
        outputs = run_split(out_dir, split, instances, solve, config_key)
        if split == "train":
            for inst in instances:
                theta = np.asarray(outputs[inst["id"]])
                train_gains[inst["experiment"]].append(accuracy(theta, inst["theta_star"]) - accuracy(inst["theta_0"], inst["theta_star"]))

    metadata = {
        "config": vars(args),
        "config_key": config_key,
        "ray_horizon_per_experiment": horizons,
        "sgd_learning_rate_per_experiment": {e: h * math.sqrt(2.0 * math.pi) / args.steps for e, h in horizons.items()},
        "train_mean_gain_self_check": {e: sum(g) / len(g) for e, g in train_gains.items() if g},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
