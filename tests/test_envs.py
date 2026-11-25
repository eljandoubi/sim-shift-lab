from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from simshift.envs import DelayLine, LiftConfig, LiftEnv, controller_config
from simshift.obs import CUBE_POS, CUBE_QUAT, EEF_POS, OBS_DIM
from simshift.shifts import NOMINAL, Randomization, Shift

ACTIONS = np.random.default_rng(0).uniform(-1, 1, size=(12, 4)).astype(np.float32)


@pytest.fixture(scope="module")
def env_b() -> Iterator[LiftEnv]:
    env = LiftEnv(LiftConfig(variant="b", horizon=30, env_seed=3))
    yield env
    env.close()


@pytest.fixture(scope="module")
def env_standard() -> Iterator[LiftEnv]:
    env = LiftEnv(LiftConfig(variant="standard", horizon=30, env_seed=3))
    yield env
    env.close()


def rollout(env: LiftEnv, seed: int, shift: Shift, actions: np.ndarray) -> np.ndarray:
    env.set_shift(shift)
    obs = [env.reset(seed=seed)]
    for action in actions:
        obs.append(env.step(action)[0])
    env.set_shift(NOMINAL)
    return np.array(obs)


def test_config_rejects_an_unknown_variant() -> None:
    with pytest.raises(ValueError):
        LiftConfig(variant="c")


def test_config_action_dims() -> None:
    assert LiftConfig(variant="standard").action_dim == 7
    assert LiftConfig(variant="b").action_dim == 4


def test_position_only_controller_has_three_arm_outputs() -> None:
    right = controller_config(position_only=True)["body_parts"]["right"]
    assert right["type"] == "OSC_POSITION"
    assert len(right["output_max"]) == len(right["output_min"]) == 3
    assert controller_config(position_only=False)["body_parts"]["right"]["type"] == "OSC_POSE"


def test_delay_line_zero_steps_passes_through() -> None:
    action = np.array([0.5, -0.5], dtype=np.float32)
    assert DelayLine(0, 2).push(action) is action


def test_delay_line_returns_zeros_then_the_old_commands() -> None:
    line = DelayLine(2, 1)
    out = [line.push(np.array([float(i)], dtype=np.float32))[0] for i in range(1, 6)]
    assert out == [0.0, 0.0, 1.0, 2.0, 3.0]


def test_delay_line_does_not_alias_the_caller_array() -> None:
    line = DelayLine(1, 1)
    action = np.array([1.0], dtype=np.float32)
    line.push(action)
    action[0] = 99.0
    assert line.push(np.array([2.0], dtype=np.float32))[0] == 1.0


def test_dimensions_and_ranges(env_b: LiftEnv, env_standard: LiftEnv) -> None:
    assert env_b.action_dim == 4 and env_standard.action_dim == 7
    assert env_b.obs_dim == OBS_DIM == len(env_b.reset(seed=1))
    assert np.all(env_b.action_low == -1) and np.all(env_b.action_high == 1)


def test_same_seed_replays_the_episode(env_b: LiftEnv) -> None:
    shift = Shift(action_delay=1, action_noise_std=0.1, obs_noise_std=0.01)
    first = rollout(env_b, 5, shift, ACTIONS[:8])
    second = rollout(env_b, 5, shift, ACTIONS[:8])
    np.testing.assert_array_equal(first, second)


def test_different_seeds_place_the_cube_differently(env_b: LiftEnv) -> None:
    first = env_b.reset(seed=1)[CUBE_POS]
    second = env_b.reset(seed=2)[CUBE_POS]
    assert not np.allclose(first, second)


def test_placement_does_not_depend_on_the_shift(env_b: LiftEnv) -> None:
    env_b.set_shift(NOMINAL)
    nominal = env_b.reset(seed=7)
    env_b.set_shift(Shift(friction_scale=0.25, cube_mass_scale=8.0, action_delay=3))
    shifted = env_b.reset(seed=7)
    env_b.set_shift(NOMINAL)
    np.testing.assert_array_equal(nominal, shifted)


def test_variant_b_fixes_the_cube_yaw_and_standard_does_not(
    env_b: LiftEnv, env_standard: LiftEnv
) -> None:
    identity = np.array([0.0, 0.0, 0.0, 1.0])
    for seed in range(5):
        np.testing.assert_allclose(env_b.reset(seed=seed)[CUBE_QUAT], identity, atol=1e-6)
    standard = np.array([env_standard.reset(seed=s)[CUBE_QUAT] for s in range(5)])
    assert np.abs(standard - identity).max() > 0.1


def test_shift_reaches_the_simulator_and_restores_exactly(env_b: LiftEnv) -> None:
    model = env_b.mujoco_model
    geoms = env_b._physics.geoms
    body = env_b._physics.body
    friction = model.geom_friction[geoms, 0].copy()
    mass = float(model.body_mass[body])
    invweight = float(model.body_invweight0[body][0])

    env_b.set_shift(Shift(friction_scale=2.0, cube_mass_scale=4.0))
    np.testing.assert_allclose(model.geom_friction[geoms, 0], friction * 2.0)
    assert model.body_mass[body] == pytest.approx(mass * 4.0)
    assert model.body_invweight0[body][0] == pytest.approx(invweight / 4.0, rel=1e-3)

    env_b.set_shift(NOMINAL)
    np.testing.assert_array_equal(model.geom_friction[geoms, 0], friction)
    assert model.body_mass[body] == mass
    assert model.body_invweight0[body][0] == pytest.approx(invweight, rel=1e-9)


def test_friction_targets_are_the_cube_and_the_two_finger_pads(env_b: LiftEnv) -> None:
    model = env_b.mujoco_model
    names = [model.geom_id2name(i) for i in env_b._physics.geoms]
    assert names[0].startswith("cube") and "vis" not in names[0]
    assert all("finger" in n and "pad" in n for n in names[1:]) and len(names) == 3


def test_shifting_the_mass_does_not_move_the_simulation_state(env_b: LiftEnv) -> None:
    env_b.reset(seed=4)
    data = env_b._env.sim.data
    qpos, qvel = data.qpos.copy(), data.qvel.copy()
    env_b.set_shift(Shift(cube_mass_scale=8.0))
    np.testing.assert_array_equal(data.qpos, qpos)
    np.testing.assert_array_equal(data.qvel, qvel)
    env_b.set_shift(NOMINAL)


def test_delay_equals_prepending_zero_commands(env_b: LiftEnv) -> None:
    delayed = rollout(env_b, 9, Shift(action_delay=2), ACTIONS[:6])
    padded = np.concatenate([np.zeros((2, 4), dtype=np.float32), ACTIONS[:4]])
    manual = rollout(env_b, 9, NOMINAL, padded)
    np.testing.assert_allclose(delayed, manual, atol=1e-9)


def test_action_noise_changes_the_run_but_replays_with_the_seed(env_b: LiftEnv) -> None:
    clean = rollout(env_b, 3, NOMINAL, ACTIONS[:6])
    noisy = rollout(env_b, 3, Shift(action_noise_std=0.4), ACTIONS[:6])
    again = rollout(env_b, 3, Shift(action_noise_std=0.4), ACTIONS[:6])
    assert not np.allclose(clean, noisy)
    np.testing.assert_array_equal(noisy, again)


def test_observation_noise_perturbs_only_the_policy_input(env_b: LiftEnv) -> None:
    zero = np.zeros((6, 4), dtype=np.float32)
    clean = rollout(env_b, 6, NOMINAL, zero)
    noisy = rollout(env_b, 6, Shift(obs_noise_std=0.02), zero)
    gap = noisy[:, EEF_POS] - clean[:, EEF_POS]
    assert 0.005 < gap.std() < 0.05
    env_b.reset(seed=6)
    clean_info = [env_b.step(a)[3]["cube_rise"] for a in zero]
    env_b.set_shift(Shift(obs_noise_std=0.02))
    env_b.reset(seed=6)
    noisy_info = [env_b.step(a)[3]["cube_rise"] for a in zero]
    env_b.set_shift(NOMINAL)
    assert clean_info == noisy_info


def test_info_reports_the_true_state(env_b: LiftEnv) -> None:
    env_b.reset(seed=8)
    for _ in range(10):
        _, _, _, info = env_b.step(np.zeros(4, dtype=np.float32))
    assert info["success"] is False and info["touched"] is False
    assert abs(info["cube_rise"]) < 2e-3
    assert info["cube_offset"] < 5e-3


def test_episode_ends_at_the_horizon(env_b: LiftEnv) -> None:
    env_b.reset(seed=2)
    done = [env_b.step(np.zeros(4, dtype=np.float32))[2] for _ in range(30)]
    assert done[:-1] == [False] * 29 and done[-1] is True


def test_randomization_draws_a_new_shift_per_episode_and_replays_with_the_seed() -> None:
    env = LiftEnv(LiftConfig(variant="b", horizon=10), randomization=Randomization())
    try:
        env.reset(seed=1)
        first = env.shift
        env.reset(seed=2)
        second = env.shift
        env.reset(seed=1)
        assert first != second and env.shift == first
        env.reset()
        assert env.shift != first
    finally:
        env.close()


def test_contact_is_reported_while_the_expert_grasps_the_cube() -> None:
    from simshift.expert import ScriptedExpert

    env = LiftEnv(LiftConfig(variant="b", horizon=80, env_seed=3))
    try:
        expert = ScriptedExpert(env.action_dim)
        expert.reset(3)
        obs = env.reset(seed=3)
        touched = []
        for _ in range(80):
            obs, _, _, info = env.step(expert.act(obs))
            touched.append(info["touched"])
            if info["success"]:
                break
        assert info["success"] and any(touched) and not touched[0]
    finally:
        env.close()
