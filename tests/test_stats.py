from __future__ import annotations

import numpy as np
import pytest

from simshift.stats import Interval, bootstrap_diff, bootstrap_rate


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_constant_outcomes_give_a_point_interval() -> None:
    ci = bootstrap_rate(np.full((3, 20), 0.37), n_boot=200, rng=rng())
    assert ci.mean == pytest.approx(0.37)
    assert ci.low == pytest.approx(0.37) and ci.high == pytest.approx(0.37)


def test_the_point_estimate_is_the_plain_mean_and_sits_inside_the_interval() -> None:
    outcomes = np.array([[1, 0, 1, 1, 0], [0, 0, 1, 0, 1], [1, 1, 1, 0, 1]], dtype=float)
    ci = bootstrap_rate(outcomes, n_boot=500, rng=rng(1))
    assert ci.mean == outcomes.mean()
    assert ci.low <= ci.mean <= ci.high


def test_a_vector_is_one_training_seed() -> None:
    ci = bootstrap_rate(np.array([1.0, 0.0, 1.0, 1.0]), n_boot=200, rng=rng())
    assert ci.mean == 0.75 and ci.low < ci.mean < ci.high


def test_interval_matches_a_replay_of_the_resampling() -> None:
    values = np.linspace(0, 1, 40).reshape(2, 20)
    ci = bootstrap_rate(values, n_boot=300, alpha=0.1, rng=rng(5))
    replay = rng(5)
    seed_idx = replay.integers(0, 2, size=(300, 2))
    episode_idx = replay.integers(0, 20, size=(300, 20))
    means = values[seed_idx[:, :, None], episode_idx[:, None, :]].mean(axis=(1, 2))
    assert ci.low == pytest.approx(np.quantile(means, 0.05))
    assert ci.high == pytest.approx(np.quantile(means, 0.95))


def test_a_wider_alpha_gives_a_narrower_interval() -> None:
    values = rng(2).integers(0, 2, size=(3, 50)).astype(float)
    narrow = bootstrap_rate(values, n_boot=800, alpha=0.5, rng=rng(3))
    wide = bootstrap_rate(values, n_boot=800, alpha=0.05, rng=rng(3))
    assert wide.high - wide.low > narrow.high - narrow.low


def test_rate_interval_covers_the_true_rate() -> None:
    truth, hits = 0.6, 0
    for trial in range(250):
        data = rng(100 + trial).random((3, 50)) < truth
        ci = bootstrap_rate(data.astype(float), n_boot=300, rng=rng(trial))
        hits += ci.low <= truth <= ci.high
    assert hits / 250 > 0.88


def test_diff_of_identical_families_is_zero() -> None:
    data = rng(4).integers(0, 2, size=(1, 30)).astype(float)
    ci = bootstrap_diff(data, data, n_boot=300, rng=rng())
    assert ci.mean == 0.0 and ci.low == 0.0 and ci.high == 0.0


def test_diff_sign_and_value() -> None:
    right = rng(6).integers(0, 2, size=(3, 60)).astype(float)
    left = np.maximum(right, rng(7).random((3, 60)) < 0.3)
    ci = bootstrap_diff(left, right, n_boot=600, rng=rng(8))
    assert ci.mean == pytest.approx(left.mean() - right.mean()) and ci.mean > 0.1
    assert ci.excludes_zero()
    assert bootstrap_diff(right, left, n_boot=600, rng=rng(8)).mean == pytest.approx(-ci.mean)


def test_pairing_removes_the_episode_difficulty() -> None:
    difficulty = rng(9).normal(size=(1, 40))
    paired = bootstrap_diff(difficulty + 0.5, difficulty, n_boot=400, rng=rng(10))
    assert paired.low == pytest.approx(0.5) and paired.high == pytest.approx(0.5)


def test_families_may_have_different_numbers_of_seeds() -> None:
    ci = bootstrap_diff(np.ones((3, 10)), np.zeros((2, 10)), n_boot=100, rng=rng())
    assert ci.mean == 1.0 and ci.low == 1.0


def test_diff_interval_covers_a_known_difference() -> None:
    hits = 0
    for trial in range(250):
        gen = rng(300 + trial)
        base = gen.random((3, 50))
        left = (base < 0.7).astype(float)
        right = (base < 0.5).astype(float)
        ci = bootstrap_diff(left, right, n_boot=300, rng=rng(trial))
        hits += ci.low <= 0.2 <= ci.high
    assert hits / 250 > 0.88


@pytest.mark.parametrize("bad", [np.zeros((2, 3, 4)), np.zeros((2, 0)), np.zeros(0)])
def test_rate_rejects_bad_shapes(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        bootstrap_rate(bad)


def test_diff_rejects_different_episode_counts() -> None:
    with pytest.raises(ValueError):
        bootstrap_diff(np.zeros((2, 5)), np.zeros((2, 6)))


def test_interval_helpers() -> None:
    assert Interval(0.1, 0.02, 0.2).excludes_zero()
    assert Interval(-0.1, -0.2, -0.02).excludes_zero()
    assert not Interval(0.0, -0.1, 0.1).excludes_zero()
    assert Interval(0.5, 0.4, 0.6).to_dict() == {"mean": 0.5, "low": 0.4, "high": 0.6}
