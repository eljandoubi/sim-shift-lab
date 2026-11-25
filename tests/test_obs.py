from __future__ import annotations

import numpy as np
import pytest

from simshift.obs import (
    CUBE_POS,
    CUBE_QUAT,
    CUBE_REL,
    EEF_POS,
    EEF_QUAT,
    GRIPPER,
    OBS_DIM,
    RunningNorm,
    add_position_noise,
    observation_vector,
)


def raw_observation() -> dict[str, np.ndarray]:
    return {
        "robot0_eef_pos": np.array([0.1, -0.2, 1.0]),
        "robot0_eef_quat": np.array([0.7, 0.0, 0.7, 0.0]),
        "robot0_gripper_qpos": np.array([0.02, -0.02]),
        "cube_pos": np.array([0.05, -0.1, 0.82]),
        "cube_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "joint_noise_key": np.array([9.0, 9.0]),
    }


def test_vector_layout() -> None:
    vec = observation_vector(raw_observation())
    assert vec.shape == (OBS_DIM,) and vec.dtype == np.float32
    np.testing.assert_allclose(vec[EEF_POS], [0.1, -0.2, 1.0])
    np.testing.assert_allclose(vec[EEF_QUAT], [0.7, 0.0, 0.7, 0.0])
    np.testing.assert_allclose(vec[GRIPPER], [0.02, -0.02])
    np.testing.assert_allclose(vec[CUBE_POS], [0.05, -0.1, 0.82])
    np.testing.assert_allclose(vec[CUBE_QUAT], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(vec[CUBE_REL], [-0.05, 0.1, -0.18], atol=1e-6)


def test_noise_only_touches_the_two_position_keys() -> None:
    raw = raw_observation()
    noisy = add_position_noise(raw, 0.01, np.random.default_rng(0))
    assert not np.allclose(noisy["robot0_eef_pos"], raw["robot0_eef_pos"])
    assert not np.allclose(noisy["cube_pos"], raw["cube_pos"])
    for key in ("robot0_eef_quat", "robot0_gripper_qpos", "cube_quat", "joint_noise_key"):
        assert noisy[key] is raw[key]


def test_noise_leaves_the_input_unchanged_and_zero_noise_is_a_copy() -> None:
    raw = raw_observation()
    before = raw["cube_pos"].copy()
    add_position_noise(raw, 0.02, np.random.default_rng(1))
    np.testing.assert_array_equal(raw["cube_pos"], before)
    same = add_position_noise(raw, 0.0, np.random.default_rng(1))
    np.testing.assert_array_equal(same["cube_pos"], before)


def test_noise_statistics() -> None:
    rng = np.random.default_rng(2)
    raw = raw_observation()
    draws = np.array(
        [add_position_noise(raw, 0.01, rng)["cube_pos"] - raw["cube_pos"] for _ in range(4000)]
    )
    assert abs(draws.mean()) < 5e-4
    assert draws.std() == pytest.approx(0.01, rel=0.05)


def test_relative_vector_follows_the_noisy_positions() -> None:
    noisy = add_position_noise(raw_observation(), 0.02, np.random.default_rng(3))
    vec = observation_vector(noisy)
    np.testing.assert_allclose(vec[CUBE_REL], vec[CUBE_POS] - vec[EEF_POS], atol=1e-6)


def test_running_norm_matches_numpy_for_uneven_batches() -> None:
    rng = np.random.default_rng(4)
    data = rng.normal([1.0, -2.0, 0.5], [0.5, 2.0, 0.1], size=(500, 3))
    norm = RunningNorm(3)
    for chunk in np.split(data, [1, 7, 8, 120, 333]):
        norm.update(chunk)
    np.testing.assert_allclose(norm.mean, data.mean(axis=0), atol=1e-10)
    np.testing.assert_allclose(norm.var, data.var(axis=0, ddof=1), atol=1e-10)
    assert norm.count == 500


def test_running_norm_single_row_updates() -> None:
    norm = RunningNorm(1)
    norm.update(np.array([0.0]))
    norm.update(np.array([2.0]))
    assert norm.var[0] == pytest.approx(2.0)
    assert norm.mean[0] == pytest.approx(1.0)


def test_running_norm_before_two_samples_is_the_identity_scale() -> None:
    norm = RunningNorm(2)
    np.testing.assert_array_equal(norm.var, [1.0, 1.0])
    norm.update(np.array([3.0, 3.0]))
    np.testing.assert_array_equal(norm.var, [1.0, 1.0])


def test_normalize_standardizes_and_clips() -> None:
    rng = np.random.default_rng(5)
    data = rng.normal(5.0, 2.0, size=(2000, 2))
    norm = RunningNorm(2)
    norm.update(data)
    z = norm.normalize(data)
    assert abs(z.mean()) < 0.05 and z.std() == pytest.approx(1.0, rel=0.05)
    assert norm.normalize(np.array([1e6, -1e6])).tolist() == [10.0, -10.0]


def test_denormalize_inverts_normalize_inside_the_clip_range() -> None:
    data = np.random.default_rng(8).normal([2.0, -1.0], [0.5, 3.0], size=(300, 2))
    norm = RunningNorm(2, clip=100.0)
    norm.update(data)
    back = norm.denormalize(norm.normalize(data))
    np.testing.assert_allclose(back, data, atol=1e-4)


def test_std_floor_keeps_constant_dimensions_finite() -> None:
    norm = RunningNorm(1, min_std=0.05)
    norm.update(np.full((50, 1), 0.3))
    assert norm.std[0] == 0.05
    assert norm.normalize(np.array([0.4]))[0] == pytest.approx(2.0)


def test_state_round_trip_keeps_the_statistics() -> None:
    norm = RunningNorm(3, clip=5.0, min_std=0.1)
    norm.update(np.random.default_rng(6).normal(size=(40, 3)))
    clone = RunningNorm.from_state_dict(norm.state_dict())
    probe = np.array([0.3, -1.0, 2.0])
    np.testing.assert_array_equal(clone.normalize(probe), norm.normalize(probe))
    assert clone.clip == 5.0 and clone.min_std == 0.1
