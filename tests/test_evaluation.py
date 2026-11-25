from __future__ import annotations

from typing import Any

import numpy as np

from simshift.evaluation import (
    EVAL_SEED_BASE,
    Episode,
    eval_seeds,
    run_episode,
    run_episodes,
    success_rate,
    summarize,
)
from simshift.shifts import NOMINAL, Shift


class Config:
    horizon = 6


class ScriptedEnv:
    """Replays a list of per-step info dicts for every episode and records the calls."""

    config = Config()

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self.steps = steps
        self.resets: list[int] = []
        self.shifts: list[Shift] = []
        self._t = 0

    def set_shift(self, shift: Shift) -> None:
        self.shifts.append(shift)

    def reset(self, seed: int | None = None) -> np.ndarray:
        self.resets.append(seed)
        self._t = 0
        return np.zeros(2)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        info = self.steps[min(self._t, len(self.steps) - 1)]
        self._t += 1
        return np.full(2, float(self._t)), 0.0, self._t >= self.config.horizon, info


class RecordingPolicy:
    def __init__(self) -> None:
        self.reset_seeds: list[int | None] = []
        self.observations: list[float] = []

    def reset(self, seed: int | None = None) -> None:
        self.reset_seeds.append(seed)

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.observations.append(float(obs[0]))
        return np.zeros(1)


def step(success: bool = False, touched: bool = False, rise: float = 0.0, offset: float = 0.0):
    return {"success": success, "touched": touched, "cube_rise": rise, "cube_offset": offset}


def test_success_stops_the_episode_and_records_the_step() -> None:
    env = ScriptedEnv([step(), step(), step(success=True), step()])
    policy = RecordingPolicy()
    episode = run_episode(env, policy, seed=11)
    assert episode == Episode(11, True, 2, None)
    assert policy.observations == [0.0, 1.0, 2.0]


def test_seed_goes_to_the_environment_and_the_policy() -> None:
    env, policy = ScriptedEnv([step(success=True)]), RecordingPolicy()
    run_episode(env, policy, seed=5)
    assert env.resets == [5] and policy.reset_seeds == [5]


def test_failure_is_classified_from_the_whole_episode() -> None:
    env = ScriptedEnv([step(), step(touched=True), step(touched=True, rise=0.01), step()])
    episode = run_episode(env, RecordingPolicy(), seed=1)
    assert episode.success is False and episode.first_success_step is None
    assert episode.failure_mode == "lifted_then_dropped"


def test_a_failed_episode_runs_to_the_horizon() -> None:
    env, policy = ScriptedEnv([step()]), RecordingPolicy()
    episode = run_episode(env, policy, seed=1)
    assert len(policy.observations) == Config.horizon
    assert episode.failure_mode == "never_touched"


def test_run_episodes_sets_the_shift_once_and_uses_every_seed() -> None:
    env = ScriptedEnv([step(success=True)])
    shift = Shift(action_delay=2)
    episodes = run_episodes(env, RecordingPolicy(), shift, [3, 4, 5])
    assert env.shifts == [shift] and env.resets == [3, 4, 5]
    assert [e.seed for e in episodes] == [3, 4, 5]


def test_eval_seeds_start_above_the_demonstration_range() -> None:
    assert eval_seeds(3) == [EVAL_SEED_BASE, EVAL_SEED_BASE + 1, EVAL_SEED_BASE + 2]


def test_success_rate_and_summary() -> None:
    episodes = [
        Episode(0, True, 10, None),
        Episode(1, True, 20, None),
        Episode(2, False, None, "never_touched"),
        Episode(3, False, None, "pushed_away"),
    ]
    assert success_rate(episodes) == 0.5
    summary = summarize(episodes)
    assert summary["episodes"] == 4 and summary["mean_first_success_step"] == 15.0
    assert summary["failure_modes"]["never_touched"] == 1
    assert summary["failure_modes"]["pushed_away"] == 1


def test_summary_without_a_success_has_no_mean_step() -> None:
    summary = summarize([Episode(0, False, None, "never_touched")])
    assert summary["mean_first_success_step"] is None and summary["success_rate"] == 0.0


def test_episode_dict_round_trip_fields() -> None:
    assert Episode(1, True, 4, None).to_dict() == {
        "seed": 1,
        "success": True,
        "first_success_step": 4,
        "failure_mode": None,
    }


def test_nominal_shift_is_accepted() -> None:
    env = ScriptedEnv([step(success=True)])
    assert run_episodes(env, RecordingPolicy(), NOMINAL, [0])[0].success
