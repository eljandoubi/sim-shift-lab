"""A tiny environment with the interface of LiftEnv, for testing the plumbing around it."""

from __future__ import annotations

from typing import Any

import numpy as np


class FakeEnv:
    obs_dim = 3
    action_dim = 2
    action_low = -np.ones(2, dtype=np.float32)
    action_high = np.ones(2, dtype=np.float32)

    def __init__(self, index: int = 0, horizon: int = 4) -> None:
        self.index = index
        self.horizon = horizon
        self.t = 0
        self.shift: Any = None
        self.closed = False

    def reset(self, seed: int | None = None) -> np.ndarray:
        self.t = 0
        return np.array([self.index, -1 if seed is None else seed, 0.0], dtype=np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if action[0] > 5:
            raise RuntimeError("action out of range")
        self.t += 1
        obs = np.array([self.index, self.t, action[0]], dtype=np.float32)
        info = {"success": bool(action[0] > 0.5)}
        return obs, float(action.sum()), self.t >= self.horizon, info

    def set_shift(self, shift: Any) -> None:
        self.shift = shift

    def close(self) -> None:
        self.closed = True


def make_fake_env(index: int) -> FakeEnv:
    return FakeEnv(index)
