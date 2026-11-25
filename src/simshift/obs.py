"""Observation vector layout, position noise and running normalization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

EEF_POS = slice(0, 3)
EEF_QUAT = slice(3, 7)
GRIPPER = slice(7, 9)
CUBE_POS = slice(9, 12)
CUBE_QUAT = slice(12, 16)
CUBE_REL = slice(16, 19)
OBS_DIM = 19

POSITION_KEYS = ("robot0_eef_pos", "cube_pos")


def add_position_noise(
    raw: Mapping[str, np.ndarray], std: float, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Copy of `raw` with Gaussian noise (meters) on the end-effector and cube positions."""
    noisy = dict(raw)
    if std > 0:
        for key in POSITION_KEYS:
            noisy[key] = raw[key] + rng.normal(0.0, std, size=3)
    return noisy


def observation_vector(raw: Mapping[str, np.ndarray]) -> np.ndarray:
    """End-effector pose, finger opening, cube pose and the cube position relative to the gripper.

    The relative vector is computed here, from the (possibly noisy) positions, so that it stays
    consistent with them.
    """
    eef_pos, cube_pos = raw["robot0_eef_pos"], raw["cube_pos"]
    vector = np.concatenate(
        [
            eef_pos,
            raw["robot0_eef_quat"],
            raw["robot0_gripper_qpos"],
            cube_pos,
            raw["cube_quat"],
            cube_pos - eef_pos,
        ]
    )
    return vector.astype(np.float32)


class RunningNorm:
    """Running mean and variance (Chan's parallel update) with clipped, floored normalization."""

    def __init__(self, dim: int, clip: float = 10.0, min_std: float = 1e-2) -> None:
        self.dim = dim
        self.clip = clip
        self.min_std = min_std
        self.count = 0.0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)

    def update(self, batch: np.ndarray) -> None:
        rows = np.asarray(batch, dtype=np.float64).reshape(-1, self.dim)
        if len(rows) == 0:
            return
        batch_mean = rows.mean(axis=0)
        batch_m2 = ((rows - batch_mean) ** 2).sum(axis=0)
        total = self.count + len(rows)
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * len(rows) / total
        self.m2 = self.m2 + batch_m2 + delta**2 * self.count * len(rows) / total
        self.count = total

    @property
    def var(self) -> np.ndarray:
        if self.count < 2:
            return np.ones(self.dim)
        return self.m2 / (self.count - 1)

    @property
    def std(self) -> np.ndarray:
        return np.maximum(np.sqrt(self.var), self.min_std)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def denormalize(self, z: np.ndarray) -> np.ndarray:
        return (np.asarray(z, dtype=np.float64) * self.std + self.mean).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean.tolist(),
            "m2": self.m2.tolist(),
            "clip": self.clip,
            "min_std": self.min_std,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> RunningNorm:
        norm = cls(len(state["mean"]), clip=state["clip"], min_std=state["min_std"])
        norm.count = float(state["count"])
        norm.mean = np.asarray(state["mean"], dtype=np.float64)
        norm.m2 = np.asarray(state["m2"], dtype=np.float64)
        return norm
