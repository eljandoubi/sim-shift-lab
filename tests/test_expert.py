from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from simshift.evaluation import EVAL_SEED_BASE
from simshift.expert import (
    CLOSE,
    CLOSED_WIDTH,
    OPEN,
    Demonstrations,
    ScriptedExpert,
    collect_demonstrations,
    demo_seed_start,
)
from simshift.obs import CUBE_POS, EEF_POS, GRIPPER, OBS_DIM

CUBE = np.array([0.0, 0.0, 0.82])


def observation(eef: tuple[float, float, float], width: float) -> np.ndarray:
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[EEF_POS] = eef
    obs[CUBE_POS] = CUBE
    obs[GRIPPER] = [width / 2, -width / 2]
    return obs


def quiet_expert(action_dim: int = 4) -> ScriptedExpert:
    expert = ScriptedExpert(action_dim, action_noise=0.0, jitter=False)
    expert.reset(0)
    return expert


def test_far_from_the_cube_it_moves_over_it_with_the_gripper_open() -> None:
    action = quiet_expert().act(observation((0.15, -0.1, 1.0), width=0.08))
    assert action[0] < 0 and action[1] > 0 and action[3] == OPEN


def test_aligned_and_high_it_descends_with_the_gripper_open() -> None:
    action = quiet_expert().act(observation((0.0, 0.0, 0.95), width=0.08))
    assert action[2] < -0.3 and abs(action[0]) < 1e-6 and action[3] == OPEN


def test_the_descent_waits_for_the_horizontal_error_to_shrink() -> None:
    expert = quiet_expert()
    off_axis = expert.act(observation((0.05, 0.0, 0.86), width=0.08))
    on_axis = expert.act(observation((0.0, 0.0, 0.86), width=0.08))
    assert off_axis[2] > on_axis[2]


def test_low_enough_above_the_cube_it_closes_and_stays_still() -> None:
    action = quiet_expert().act(observation((0.0, 0.0, 0.835), width=0.08))
    assert action[3] == CLOSE and abs(action[2]) < 0.2


def test_with_the_fingers_closed_on_the_cube_it_lifts() -> None:
    action = quiet_expert().act(observation((0.0, 0.0, 0.84), width=CLOSED_WIDTH - 0.004))
    assert action[2] > 0.5 and action[3] == CLOSE


def test_a_missed_grasp_opens_the_gripper_to_try_again() -> None:
    action = quiet_expert().act(observation((0.0, 0.0, 0.92), width=0.0))
    assert action[3] == OPEN and action[2] < 0


def test_the_action_has_the_size_of_the_controller() -> None:
    four = quiet_expert(4).act(observation((0.1, 0.0, 1.0), 0.08))
    seven = quiet_expert(7).act(observation((0.1, 0.0, 1.0), 0.08))
    assert four.shape == (4,) and seven.shape == (7,)
    assert seven[6] == OPEN and np.all(seven[3:6] == 0)
    np.testing.assert_allclose(four[:3], seven[:3])


def test_actions_stay_inside_the_range_even_with_noise() -> None:
    expert = ScriptedExpert(4, action_noise=0.5)
    expert.reset(1)
    for _ in range(50):
        action = expert.act(observation((0.2, 0.2, 1.0), 0.08))
        assert np.all(np.abs(action) <= 1.0)


def test_a_seed_fixes_the_jitter_and_the_noise() -> None:
    obs = observation((0.1, 0.05, 0.95), 0.08)
    first, second = ScriptedExpert(4), ScriptedExpert(4)
    first.reset(3)
    second.reset(3)
    np.testing.assert_array_equal(first.act(obs), second.act(obs))
    second.reset(4)
    assert second.jitter != first.jitter


def test_jitter_can_be_switched_off() -> None:
    expert = ScriptedExpert(4, jitter=False)
    before = expert.jitter
    expert.reset(5)
    assert expert.jitter == before


class ScriptedEnv:
    """Succeeds on the second step for even seeds and never otherwise."""

    config = SimpleNamespace(horizon=5)

    def reset(self, seed: int) -> np.ndarray:
        self.seed, self.t = seed, 0
        return observation((0.1, 0.0, 1.0), 0.08)

    def step(self, action: np.ndarray):
        self.t += 1
        win = self.seed % 2 == 0 and self.t == 2
        return observation((0.1, 0.0, 1.0), 0.08), 0.0, self.t >= 5, {"success": win}


def test_collection_keeps_successful_episodes_whole() -> None:
    demos = collect_demonstrations(
        ScriptedEnv(), ScriptedExpert(4), count=3, seed_start=10, max_attempts=20
    )
    assert demos.seeds == [10, 12, 14] and demos.attempts == 5
    assert [len(o) for o in demos.observations] == [2, 2, 2]
    assert demos.actions[0].shape == (2, 4)


def test_collection_fails_loudly_when_the_expert_cannot_succeed() -> None:
    with pytest.raises(RuntimeError, match="collected 1 of 5"):
        collect_demonstrations(
            ScriptedEnv(), ScriptedExpert(4), count=5, seed_start=0, max_attempts=2
        )


def test_demonstration_seed_blocks_do_not_overlap_or_reach_the_evaluation_seeds() -> None:
    starts = [demo_seed_start(seed) for seed in range(1, 11)]
    assert all(b - a >= 1000 for a, b in zip(starts, starts[1:], strict=False))
    assert max(starts) + 1000 <= EVAL_SEED_BASE


def test_demonstrations_can_be_cut_to_the_first_episodes() -> None:
    demos = Demonstrations([np.zeros((2, 3))] * 4, [np.zeros((2, 4))] * 4, [1, 2, 3, 4], 9)
    assert demos.first(2).seeds == [1, 2] and demos.count == 4


@pytest.mark.slow
def test_the_expert_lifts_the_cube_in_simulation() -> None:
    from simshift.envs import LiftConfig, LiftEnv
    from simshift.evaluation import eval_seeds, run_episodes
    from simshift.shifts import NOMINAL

    env = LiftEnv(LiftConfig(variant="b", env_seed=7))
    try:
        expert = ScriptedExpert(env.action_dim)
        episodes = run_episodes(env, expert, NOMINAL, eval_seeds(20))
    finally:
        env.close()
    assert np.mean([e.success for e in episodes]) >= 0.9
