"""Run policies on seeded episodes and summarize the outcomes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np

from simshift.failure_modes import Trace, classify_failure, count_labels
from simshift.shifts import Shift

EVAL_SEED_BASE = 100_000  # evaluation episodes use seeds from here; demonstrations use lower ones


class Policy(Protocol):
    def reset(self, seed: int | None = None) -> None: ...

    def act(self, obs: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Episode:
    seed: int
    success: bool
    first_success_step: int | None
    failure_mode: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def eval_seeds(count: int) -> list[int]:
    return [EVAL_SEED_BASE + i for i in range(count)]


def run_episode(env: Any, policy: Policy, seed: int) -> Episode:
    """One episode, stopped at the first success; a failure is classified from its traces."""
    obs = env.reset(seed=seed)
    policy.reset(seed)
    touched: list[bool] = []
    rise: list[float] = []
    offset: list[float] = []
    for step in range(env.config.horizon):
        obs, _, done, info = env.step(policy.act(obs))
        if info["success"]:
            return Episode(seed, True, step, None)
        touched.append(info["touched"])
        rise.append(info["cube_rise"])
        offset.append(info["cube_offset"])
        if done:
            break
    trace = Trace(np.array(touched), np.array(rise), np.array(offset))
    return Episode(seed, False, None, classify_failure(trace))


def run_episodes(env: Any, policy: Policy, shift: Shift, seeds: Sequence[int]) -> list[Episode]:
    env.set_shift(shift)
    return [run_episode(env, policy, seed) for seed in seeds]


def success_rate(episodes: Sequence[Episode]) -> float:
    return float(np.mean([e.success for e in episodes]))


def summarize(episodes: Sequence[Episode]) -> dict[str, Any]:
    steps = [e.first_success_step for e in episodes if e.first_success_step is not None]
    failures = [e.failure_mode for e in episodes if e.failure_mode is not None]
    return {
        "episodes": len(episodes),
        "success_rate": success_rate(episodes),
        "mean_first_success_step": float(np.mean(steps)) if steps else None,
        "failure_modes": count_labels(failures),
    }
