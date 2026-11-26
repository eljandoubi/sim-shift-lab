"""Pilot runs: short trainings recorded with their settings, curve and nominal success."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from simshift.envs import LiftConfig, LiftEnv
from simshift.evaluation import eval_seeds, run_episodes, success_rate, summarize
from simshift.expert import ScriptedExpert, collect_demonstrations, demo_seed_start
from simshift.files import write_json
from simshift.imitation import BCConfig, ChunkPolicy, build_chunks, train_bc
from simshift.ppo import PPOConfig, train_ppo
from simshift.shifts import NOMINAL, Randomization, Shift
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
    randomization: Randomization | None = None,
) -> dict[str, Any]:
    """Train PPO (on randomized physics when asked), evaluate on nominal episodes."""
    env_config = LiftConfig(variant=variant, env_seed=seed * 100)
    vec = lift_vec_env(config.num_envs, env_config, randomization)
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
        "randomization": asdict(randomization) if randomization else None,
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


def run_expert_pilot(
    name: str, variant: str, eval_episodes: int, out_dir: Path, shift: Shift = NOMINAL
) -> dict[str, Any]:
    """The scripted expert on episodes under one shift (nominal by default)."""
    env = LiftEnv(LiftConfig(variant=variant, env_seed=EVAL_ENV_SEED))
    try:
        started = time.perf_counter()
        episodes = run_episodes(
            env, ScriptedExpert(env.action_dim), shift, eval_seeds(eval_episodes)
        )
        seconds = time.perf_counter() - started
    finally:
        env.close()
    result = {
        "name": name,
        "kind": "expert_pilot",
        "variant": variant,
        "seed": 0,
        "shift": shift.to_dict(),
        "code": git_state(),
        "eval": {
            **summarize(episodes),
            "seconds": seconds,
            "episodes_detail": [e.to_dict() for e in episodes],
        },
    }
    write_json(out_dir / f"expert_{name}.json", result)
    return result


def run_bc_pilot(
    name: str,
    variant: str,
    config: BCConfig,
    demos: int,
    seed: int,
    eval_episodes: int,
    out_dir: Path,
    runs_dir: Path,
    log: Callable[[dict[str, float]], None] | None = None,
) -> dict[str, Any]:
    """Collect expert demonstrations, train one policy, evaluate it on nominal episodes."""
    env = LiftEnv(LiftConfig(variant=variant, env_seed=seed * 100))
    try:
        expert = ScriptedExpert(env.action_dim)
        started = time.perf_counter()
        collected = collect_demonstrations(
            env, expert, demos, demo_seed_start(seed), max_attempts=3 * demos
        )
        collect_seconds = time.perf_counter() - started
    finally:
        env.close()

    data = build_chunks(collected.observations, collected.actions, config.horizon)
    started = time.perf_counter()
    model, history = train_bc(data, config, seed, log)
    train_seconds = time.perf_counter() - started
    checkpoint = runs_dir / name / "bc.pt"
    model.save(checkpoint)

    eval_env = LiftEnv(LiftConfig(variant=variant, env_seed=EVAL_ENV_SEED))
    try:
        started = time.perf_counter()
        episodes = run_episodes(eval_env, ChunkPolicy(model), NOMINAL, eval_seeds(eval_episodes))
        eval_seconds = time.perf_counter() - started
        reference = run_episodes(eval_env, expert, NOMINAL, eval_seeds(eval_episodes))
    finally:
        eval_env.close()

    result = {
        "name": name,
        "kind": "bc_pilot",
        "variant": variant,
        "seed": seed,
        "code": git_state(),
        "bc": config.to_dict(),
        "demonstrations": {
            "count": collected.count,
            "attempts": collected.attempts,
            "samples": len(data.obs),
            "mean_length": float(np.mean([len(o) for o in collected.observations])),
            "collect_seconds": collect_seconds,
        },
        "train_seconds": train_seconds,
        "eval": {
            **summarize(episodes),
            "seconds": eval_seconds,
            "episodes_detail": [e.to_dict() for e in episodes],
        },
        "expert_success_rate": success_rate(reference),
        "curve": history,
        "checkpoint": str(checkpoint),
    }
    write_json(out_dir / f"bc_{name}.json", result)
    return result
