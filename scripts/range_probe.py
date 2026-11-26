"""Run one PPO checkpoint on many shift levels to see where its success starts to drop.

It was run once, on the nominal PPO pilot `b1`, before the test levels and the randomization
ranges in `simshift.shifts` were fixed. No other policy was probed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from simshift.envs import LiftConfig, LiftEnv
from simshift.evaluation import eval_seeds, run_episodes, summarize
from simshift.files import write_json
from simshift.pilots import EVAL_ENV_SEED, git_state
from simshift.ppo import PPOPolicy
from simshift.shifts import cell_name, family_shift

PROBE_LEVELS = {
    "friction": (0.02, 0.05, 0.1, 0.25, 0.5, 2.0, 4.0, 8.0, 16.0, 32.0),
    "mass": (0.5, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0),
    "delay": (1, 2, 3, 4, 5, 6, 8),
    "action_noise": (0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5),
    "obs_noise": (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("results/pilot/range_probe.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    policy = PPOPolicy.load(args.checkpoint)
    env = LiftEnv(LiftConfig(variant="b", env_seed=EVAL_ENV_SEED))
    seeds = eval_seeds(args.episodes)
    cells = {}
    try:
        for family, levels in PROBE_LEVELS.items():
            for level in levels:
                summary = summarize(run_episodes(env, policy, family_shift(family, level), seeds))
                name = cell_name(family, level)
                cells[name] = {k: summary[k] for k in ("success_rate", "failure_modes")}
                print(f"{name:18s} {summary['success_rate']:.2f}", flush=True)
    finally:
        env.close()
    record = {
        "checkpoint": str(args.checkpoint),
        "episodes": args.episodes,
        "code": git_state(),
        "cells": cells,
    }
    write_json(args.output, record)


if __name__ == "__main__":
    main()
