"""Bootstrap intervals for success rates and paired differences between policy families."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0

    def to_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "low": self.low, "high": self.high}


def _as_matrix(values: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.size == 0:
        raise ValueError(f"{name} must be a non-empty (seeds, episodes) array")
    return matrix


def _resampled_means(
    matrix: np.ndarray, seed_idx: np.ndarray, episode_idx: np.ndarray
) -> np.ndarray:
    """Mean of matrix[seeds, episodes] for every bootstrap replicate."""
    picked = matrix[seed_idx[:, :, None], episode_idx[:, None, :]]
    return picked.mean(axis=(1, 2))


def _interval(point: float, replicates: np.ndarray, alpha: float) -> Interval:
    low, high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2])
    return Interval(float(point), float(low), float(high))


def bootstrap_rate(
    outcomes: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> Interval:
    """Mean of a (training seeds, evaluation episodes) array with a percentile interval.

    Each replicate resamples the training seeds and, independently, the evaluation episodes.
    """
    matrix = _as_matrix(outcomes, "outcomes")
    rng = rng or np.random.default_rng()
    seeds, episodes = matrix.shape
    seed_idx = rng.integers(0, seeds, size=(n_boot, seeds))
    episode_idx = rng.integers(0, episodes, size=(n_boot, episodes))
    return _interval(matrix.mean(), _resampled_means(matrix, seed_idx, episode_idx), alpha)


def bootstrap_diff(
    left: np.ndarray,
    right: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> Interval:
    """Mean of left minus right for two families evaluated on the same episodes.

    The columns are the shared episodes: each replicate draws one set of episodes for both
    families (the paired design) and draws the training seeds of each family on its own.
    """
    a, b = _as_matrix(left, "left"), _as_matrix(right, "right")
    if a.shape[1] != b.shape[1]:
        raise ValueError("both families need the same evaluation episodes")
    rng = rng or np.random.default_rng()
    episodes = a.shape[1]
    episode_idx = rng.integers(0, episodes, size=(n_boot, episodes))
    seeds_a = rng.integers(0, a.shape[0], size=(n_boot, a.shape[0]))
    seeds_b = rng.integers(0, b.shape[0], size=(n_boot, b.shape[0]))
    replicates = _resampled_means(a, seeds_a, episode_idx) - _resampled_means(
        b, seeds_b, episode_idx
    )
    return _interval(a.mean() - b.mean(), replicates, alpha)
