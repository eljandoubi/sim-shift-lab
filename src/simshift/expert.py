"""Scripted Lift expert: reads the observation, moves over the cube, descends, closes, lifts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from simshift.evaluation import Policy
from simshift.obs import CUBE_POS, EEF_POS, GRIPPER

OPEN, CLOSE = -1.0, 1.0
GRASP_HEIGHT = 0.02  # gripper site above the cube center when closing
CLOSE_HEIGHT = 0.03  # close the fingers below this height above the cube center
ALIGNED_XY = 0.008  # horizontal error below which the descent is allowed
FUNNEL = 20.0  # extra height allowed per meter of horizontal error
CLOSE_XY = 0.015
CLOSED_WIDTH = 0.046  # finger opening below which the cube is held
LIFT_XY = 0.02


@dataclass(frozen=True)
class Jitter:
    """Per-episode variation of the waypoints, so demonstrations are not identical."""

    hover: float
    lift_height: float
    gain: float
    xy_offset: tuple[float, float]


class ScriptedExpert:
    """The command depends on the observation only (plus a per-episode jitter and small noise).

    A learner that sees the same observation can therefore represent the expert exactly:
    the phase is read from the horizontal error, the height above the cube and the finger opening.
    It never rotates the gripper: that is enough for variant b, and for about three quarters
    of the episodes on the standard variant, where the cube yaw is random (the pilot table
    in the README has the measured rate).
    """

    def __init__(self, action_dim: int, action_noise: float = 0.02, jitter: bool = True) -> None:
        self.action_dim = action_dim
        self.action_noise = action_noise
        self.use_jitter = jitter
        self.jitter = Jitter(0.10, 0.09, 10.0, (0.0, 0.0))
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)
        if self.use_jitter:
            self.jitter = Jitter(
                hover=float(self._rng.uniform(0.08, 0.13)),
                lift_height=float(self._rng.uniform(0.07, 0.12)),
                gain=float(self._rng.uniform(8.0, 12.0)),
                xy_offset=tuple(self._rng.normal(0.0, 0.003, size=2)),
            )

    def act(self, obs: np.ndarray) -> np.ndarray:
        eef, cube = obs[EEF_POS], obs[CUBE_POS]
        width = float(obs[GRIPPER][0] - obs[GRIPPER][1])
        target_xy = cube[:2] + np.array(self.jitter.xy_offset)
        xy_error = float(np.linalg.norm(target_xy - eef[:2]))
        height = float(eef[2] - cube[2])

        holding = width < CLOSED_WIDTH and height < 0.05 and xy_error < LIFT_XY
        if holding:
            goal_height, grip = self.jitter.lift_height, CLOSE
        else:
            above = min(self.jitter.hover, FUNNEL * max(xy_error - ALIGNED_XY, 0.0))
            goal_height = GRASP_HEIGHT + above
            grip = CLOSE if height < CLOSE_HEIGHT and xy_error < CLOSE_XY else OPEN

        goal = np.array([target_xy[0], target_xy[1], cube[2] + goal_height])
        move = np.clip(self.jitter.gain * (goal - eef), -1.0, 1.0)
        move = move + self._rng.normal(0.0, self.action_noise, size=3)
        action = np.zeros(self.action_dim)
        action[:3] = move
        action[-1] = grip
        return np.clip(action, -1.0, 1.0).astype(np.float32)


@dataclass(frozen=True)
class Demonstrations:
    """Successful expert episodes kept apart, so a chunk never spans two episodes."""

    observations: list[np.ndarray]
    actions: list[np.ndarray]
    seeds: list[int]
    attempts: int

    @property
    def count(self) -> int:
        return len(self.seeds)

    def first(self, count: int) -> Demonstrations:
        return Demonstrations(
            self.observations[:count], self.actions[:count], self.seeds[:count], self.attempts
        )


def demo_seed_start(seed: int) -> int:
    """First episode seed of the demonstrations for one training seed.

    Each training seed gets its own block of 1000 seeds, all below the evaluation range, so a
    policy is never evaluated on an episode it was shown.
    """
    return 1_000 * seed


def collect_demonstrations(
    env: Any, expert: Policy, count: int, seed_start: int, max_attempts: int
) -> Demonstrations:
    """Run the expert on consecutive seeds and keep the episodes that reach success.

    An episode stops at its first success, so the closing phase and the start of the lift are in
    the data but nothing after the success is.
    """
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    seeds: list[int] = []
    attempts = 0
    while len(seeds) < count and attempts < max_attempts:
        seed = seed_start + attempts
        attempts += 1
        obs = env.reset(seed=seed)
        expert.reset(seed)
        episode_obs: list[np.ndarray] = []
        episode_actions: list[np.ndarray] = []
        for _ in range(env.config.horizon):
            action = expert.act(obs)
            episode_obs.append(obs)
            episode_actions.append(action)
            obs, _, done, info = env.step(action)
            if info["success"]:
                observations.append(np.array(episode_obs))
                actions.append(np.array(episode_actions))
                seeds.append(seed)
                break
            if done:
                break
    if len(seeds) < count:
        raise RuntimeError(
            f"collected {len(seeds)} of {count} demonstrations in {attempts} attempts"
        )
    return Demonstrations(observations, actions, seeds, attempts)
