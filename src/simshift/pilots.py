"""Pilot runs: short trainings recorded with their settings, curve and nominal success."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from simshift.envs import LiftConfig, LiftEnv
from simshift.evaluation import eval_seeds, run_episodes, summarize
from simshift.files import write_json
from simshift.ppo import PPOConfig, train_ppo
from simshift.shifts import NOMINAL
from simshift.vec_env import lift_vec_env

EVAL_ENV_SEED = 7  # one cube size for every evaluation, so policies face the same episodes


def git_state() -> dict[str, Any]:
    """The commit the code was run from, and whether the tree had uncommitted changes."""
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
        ).stdout.strip()
    )
    return {"commit": commit, "uncommitted_changes": dirty}


def run_ppo_pilot(
    name: str,
    variant: str,
    config: PPOConfig,
    seed: int,
    eval_episodes: int,
    out_dir: Path,
    runs_dir: Path,
    log: Callable[[dict[str, float]], None] | None = None,
) -> dict[str, Any]:
    """Train PPO on nominal physics, evaluate it on nominal episodes and record everything."""
    env_config = LiftConfig(variant=variant, env_seed=seed * 100)
    vec = lift_vec_env(config.num_envs, env_config)
    started = time.perf_counter()
    try:
        policy, history = train_ppo(vec, config, seed, log)
    finally:
        vec.close()
    train_seconds = time.perf_counter() - started

    checkpoint = runs_dir / name / "ppo.pt"
    policy.save(checkpoint)
    env = LiftEnv(LiftConfig(variant=variant, env_seed=EVAL_ENV_SEED))
    try:
        started = time.perf_counter()
        episodes = run_episodes(env, policy, NOMINAL, eval_seeds(eval_episodes))
        eval_seconds = time.perf_counter() - started
    finally:
        env.close()

    result = {
        "name": name,
        "kind": "ppo_pilot",
        "variant": variant,
        "seed": seed,
        "code": git_state(),
        "ppo": config.to_dict(),
        "train_seconds": train_seconds,
        "train_steps_per_second": history[-1]["steps"] / train_seconds if history else None,
        "eval": {
            **summarize(episodes),
            "seconds": eval_seconds,
            "episodes_detail": [e.to_dict() for e in episodes],
        },
        "curve": history,
        "checkpoint": str(checkpoint),
    }
    write_json(out_dir / f"ppo_{name}.json", result)
    return result
