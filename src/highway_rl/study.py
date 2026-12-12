"""Reproduce the matched-seed reward study. Run from the repository root."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

from highway_rl import __version__
from highway_rl.config import SEED_SPLITS

SEEDS = (41, 73, 113)
SPLITS = ("test", "confirmation")
BASELINES = ("mask-priority", "margin-priority", "maskable-ppo")
COMMON = ["shield_rear_ttc=3", "check_pass_window=true", "prepare_speed=30"]
FEATURES = ["decision_features=true"]
REWARDS = {
    "legacy": [],
    "outcome": [
        "overtake_reward=0",
        "right_lane_reward=0",
        "blocked_keep_penalty=0",
        "high_speed_reward=0.5",
        "pass_success_reward=6",
        "pass_expired_penalty=-3",
        "open_road_change_penalty=-2",
        "lane_change_reward=-0.15",
    ],
}
TRAINING = [
    "--mask-actions",
    "--n-envs",
    "1",
    "--vec-env",
    "dummy",
    "--total-timesteps",
    "16384",
    "--n-steps",
    "256",
    "--batch-size",
    "64",
    "--learning-rate",
    "0.001",
    "--n-epochs",
    "8",
    "--gamma",
    "0.99",
    "--ent-coef",
    "0.01",
    "--device",
    "cpu",
    "--checkpoint-every",
    "4096",
]
LEARNED = {f"{arm}_{seed}": (arm, seed) for arm in REWARDS for seed in SEEDS}
RELEASE = Path("models/ppo_highway_v1.0.0.zip")
BOOTSTRAP_SEED = 20261212
RESAMPLES = 5000


def _run(module, args, log):
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as out:
        subprocess.run(
            [sys.executable, "-m", f"highway_rl.{module}", *args],
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )


def train_one(label: str, work: Path):
    arm, seed = LEARNED[label]
    _run(
        "train",
        [
            *TRAINING,
            "--seed",
            str(seed),
            "--model-path",
            work / label / "model",
            "--log-dir",
            work / label,
            "--set",
            *COMMON,
            *FEATURES,
            *REWARDS[arm],
        ],
        work / f"{label}.log",
    )


def export_models(work: Path, models: Path):
    """Keep the standard SB3 format and omit Adam moments for evaluation."""
    from sb3_contrib import MaskablePPO

    models.mkdir(parents=True, exist_ok=True)
    for label, (_, seed) in LEARNED.items():
        model = MaskablePPO.load(work / label / "model.zip", device="cpu")
        if model.seed != seed or model.num_timesteps != 16384:
            raise ValueError(f"Wrong training run for {label}")
        model.policy.optimizer.state.clear()
        model.save(models / f"{label}.zip")


def evaluation_settings(label):
    return COMMON + (FEATURES if label in LEARNED or label == "margin-priority" else [])


def evaluate_one(label: str, work: Path, models: Path):
    algorithm = "maskable-ppo" if label in LEARNED else label
    checkpoint = models / f"{label}.zip" if label in LEARNED else RELEASE
    for split in SPLITS:
        name = f"{label}_{split}"
        _run(
            "evaluate",
            [
                "--algorithm",
                algorithm,
                "--model-path",
                checkpoint,
                "--split",
                split,
                "--output-dir",
                work / name,
                "--set",
                *evaluation_settings(label),
            ],
            work / f"{name}.log",
        )


def paired_intervals(candidate, comparator):
    """Pair traffic draws across arms, resample training seeds and scenes separately.

    Arrays have shape (training runs, traffic seeds, 3) for passes, attempts
    and collisions. A single deterministic baseline is broadcast over runs.
    """
    a, b = np.asarray(candidate), np.asarray(comparator)
    if a.ndim != 3 or a.shape[-1] != 3 or b.shape not in (a.shape, (1, *a.shape[1:])):
        raise ValueError("Incompatible paired runs")
    b = np.broadcast_to(b, a.shape)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n, m, _ = a.shape

    def metrics(data):
        passes, attempts, collisions = np.moveaxis(data.mean(axis=(-3, -2)), -1, 0)
        rate = np.divide(
            passes, attempts, where=attempts > 0, out=np.full_like(passes, np.nan)
        )
        return np.stack([passes, attempts, 100 * rate, 100 * collisions], axis=-1)

    # Reuse each traffic resample for *all* training runs in that draw.
    seeds = rng.integers(n, size=(RESAMPLES, n, 1))
    scenes = rng.integers(m, size=(RESAMPLES, 1, m))
    delta = metrics(a) - metrics(b)
    draws = metrics(a[seeds, scenes]) - metrics(b[seeds, scenes])
    if not np.isfinite(delta).all():
        raise ValueError("No pass attempts, success fraction undefined")
    bounds = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return np.column_stack((delta, bounds.T))


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_run(work, label, split):
    directory = work / f"{label}_{split}"
    meta = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    start, count = SEED_SPLITS[split]
    settings = dict(item.split("=") for item in evaluation_settings(label))
    expected = {k: json.loads(v) for k, v in settings.items()}
    if (
        meta["seed_start"] != start
        or meta["seed_split"] != split
        or meta["episodes"] != count
        or meta["config_overrides"] != expected
        or meta["algorithm"] != ("maskable-ppo" if label in LEARNED else label)
        or not meta["overtake_accounting_balanced"]
    ):
        raise ValueError(f"Mismatched protocol in {directory}")
    with (directory / "episodes.csv").open(encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    if [int(r["episode"]) for r in raw] != list(range(1, count + 1)):
        raise ValueError(f"Missing or misaligned episodes in {directory}")
    rows = []
    for i, r in enumerate(raw):
        passes, attempts = int(r["overtakes"]), int(r["overtake_attempts"])
        resolved = sum(int(v) for k, v in r.items() if k.startswith("outcome_"))
        if (
            int(r["outcome_success"]) != passes
            or resolved != attempts
            or int(r["overtake_superseded"])
            or int(r["unavailable_action_requests"])
            or int(r["shield_interventions"])
            or r["collision"] not in ("True", "False")
        ):
            raise ValueError(
                f"Invalid event accounting in {directory}, episode {i + 1}"
            )
        rows.append(
            {
                "split": split,
                "policy": label,
                "traffic_seed": start + i,
                "passes": passes,
                "attempts": attempts,
                "expired": int(r["outcome_expired"]),
                "ended": int(r["outcome_episode_ended"]),
                "collision": int(r["collision"] == "True"),
                "crash_cause": r["crash_cause"],
                "changes": int(r["lane_changes"]),
                "steps": int(r["steps"]),
                "speed_mps": round(float(r["average_speed_mps"]), 8),
            }
        )
    return rows, meta


def report(work, output):
    runs, episodes, intervals = [], [], []
    digests = {}
    for split in SPLITS:
        points = {}
        for label in (*BASELINES, *LEARNED):
            rows, meta = read_run(work, label, split)
            digest = meta["model_sha256"]
            if digest != digests.setdefault(label, digest) or (
                meta["algorithm"] == "maskable-ppo" and not digest
            ):
                raise ValueError(f"Missing or inconsistent checkpoint for {label}")
            episodes.extend(rows)
            counts = {
                k: sum(r[k] for r in rows)
                for k in (
                    "passes",
                    "attempts",
                    "expired",
                    "ended",
                    "collision",
                    "changes",
                )
            }
            runs.append(
                dict(
                    split=split,
                    policy=label,
                    episodes=len(rows),
                    **counts,
                    success_pct=round(100 * counts["passes"] / counts["attempts"], 4)
                    if counts["attempts"]
                    else None,
                    speed_mps=round(meta["average_speed_mps"], 5),
                    unavailable=meta["unavailable_action_request_rate"],
                    interventions=meta["shield_intervention_rate"],
                )
            )
            points[label] = [[r["passes"], r["attempts"], r["collision"]] for r in rows]
        groups = {arm: [points[f"{arm}_{s}"] for s in SEEDS] for arm in REWARDS}
        groups.update({label: [points[label]] for label in BASELINES})
        for baseline in ("legacy", *BASELINES):
            estimates = paired_intervals(groups["outcome"], groups[baseline])
            for field, (delta, low, high) in zip(
                (
                    "passes_per_episode",
                    "attempts_per_episode",
                    "success_pp",
                    "collision_pp",
                ),
                estimates,
            ):
                intervals.append(
                    {
                        "split": split,
                        "candidate": "outcome",
                        "comparator": baseline,
                        "metric": field,
                        "delta": round(delta, 6),
                        "lower95": round(low, 6),
                        "upper95": round(high, 6),
                    }
                )
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "runs.csv", runs)
    _write_csv(output / "episodes.csv", episodes)
    _write_csv(output / "paired.csv", intervals)
    protocol = {
        "software_version": __version__,
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in (
                "torch",
                "gymnasium",
                "highway-env",
                "stable-baselines3",
                "sb3-contrib",
                "numpy",
            )
        },
        "training_seeds": SEEDS,
        "training_args": TRAINING,
        "common": COMMON,
        "training_features": FEATURES,
        "training_rewards": REWARDS,
        "evaluation": {k: evaluation_settings(k) for k in digests},
        "traffic_start_count": {s: SEED_SPLITS[s] for s in SPLITS},
        "bootstrap_seed": BOOTSTRAP_SEED,
        "resamples": RESAMPLES,
        "model_sha256": digests,
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("train", "export", "evaluate", "report", "all")
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--work", type=Path, default=Path("logs/paired"))
    parser.add_argument("--models", type=Path, default=Path("logs/paired/models"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/paired_reproduction")
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.stage in ("train", "all"):
            list(pool.map(lambda label: train_one(label, args.work), LEARNED))
        if args.stage in ("export", "all"):
            export_models(args.work, args.models)
        if args.stage in ("evaluate", "all"):
            list(
                pool.map(
                    lambda label: evaluate_one(label, args.work, args.models),
                    (*BASELINES, *LEARNED),
                )
            )
    if args.stage in ("report", "all"):
        report(args.work, args.output)


if __name__ == "__main__":
    main()
