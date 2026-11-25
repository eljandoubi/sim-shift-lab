from __future__ import annotations

import multiprocessing as mp
import threading
from collections.abc import Iterator

import numpy as np
import pytest
from fake_env import FakeEnv, make_fake_env

from simshift.shifts import Shift
from simshift.vec_env import VecEnv, serve


class Channel:
    """Runs `serve` on a thread so the worker loop is exercised inside the test process."""

    def __init__(self, env: FakeEnv) -> None:
        self.env = env
        self.parent, child = mp.Pipe()
        self.thread = threading.Thread(target=serve, args=(child, env), daemon=True)
        self.thread.start()

    def ask(self, command: str, payload: object = None) -> tuple[str, object]:
        self.parent.send((command, payload))
        return self.parent.recv()


@pytest.fixture
def channel() -> Iterator[Channel]:
    channel = Channel(FakeEnv(index=7, horizon=3))
    yield channel
    if channel.thread.is_alive():
        channel.ask("close")
    channel.thread.join(timeout=5)


def action(first: float, second: float = 0.0) -> np.ndarray:
    return np.array([first, second], dtype=np.float32)


def test_spec_reply(channel: Channel) -> None:
    status, spec = channel.ask("spec")
    assert status == "ok" and spec["obs_dim"] == 3 and spec["action_dim"] == 2


def test_reset_passes_the_seed(channel: Channel) -> None:
    _, obs = channel.ask("reset", 42)
    assert obs.tolist() == [7.0, 42.0, 0.0]


def test_step_reply_before_the_end_has_no_episode_summary(channel: Channel) -> None:
    channel.ask("reset", 0)
    _, (obs, reward, done, info) = channel.ask("step", action(0.25, 0.5))
    assert obs.tolist() == [7.0, 1.0, 0.25] and reward == 0.75 and done is False
    assert "episode" not in info and "terminal_obs" not in info


def test_episode_end_resets_in_place_and_reports_the_summary(channel: Channel) -> None:
    channel.ask("reset", 0)
    channel.ask("step", action(0.1))
    channel.ask("step", action(0.9))
    _, (obs, reward, done, info) = channel.ask("step", action(0.2))
    assert done is True
    assert info["terminal_obs"].tolist() == [7.0, 3.0, pytest.approx(0.2)]
    assert info["episode"] == {"return": pytest.approx(1.2), "length": 3, "success": True}
    assert obs.tolist() == [7.0, -1.0, 0.0]


def test_episode_summary_starts_fresh_after_a_reset(channel: Channel) -> None:
    channel.ask("reset", 0)
    for first in (0.9, 0.0, 0.0):
        channel.ask("step", action(first))
    for _ in range(2):
        channel.ask("step", action(0.0))
    _, (_, _, _, info) = channel.ask("step", action(0.0))
    assert info["episode"]["success"] is False and info["episode"]["length"] == 3


def test_shift_command_reaches_the_environment(channel: Channel) -> None:
    shift = Shift(friction_scale=2.0)
    assert channel.ask("shift", shift) == ("ok", True)
    assert channel.env.shift == shift


def test_errors_are_reported_and_the_loop_keeps_serving(channel: Channel) -> None:
    status, message = channel.ask("step", action(9.0))
    assert status == "error" and "action out of range" in message
    status, message = channel.ask("nonsense")
    assert status == "error" and "unknown command" in message
    assert channel.ask("reset", 1)[0] == "ok"


def test_close_stops_the_loop_and_closes_the_environment(channel: Channel) -> None:
    assert channel.ask("close") == ("ok", True)
    channel.thread.join(timeout=5)
    assert not channel.thread.is_alive() and channel.env.closed


@pytest.fixture(scope="module")
def vec() -> Iterator[VecEnv]:
    vec = VecEnv(make_fake_env, num_envs=3)
    yield vec
    vec.close()


def test_vec_env_spec(vec: VecEnv) -> None:
    assert (vec.num_envs, vec.obs_dim, vec.action_dim) == (3, 3, 2)
    assert vec.action_low.tolist() == [-1.0, -1.0]


def test_vec_env_reset_with_one_seed_per_env(vec: VecEnv) -> None:
    obs = vec.reset(seeds=[10, 11, 12])
    assert obs.shape == (3, 3)
    assert obs[:, 0].tolist() == [0.0, 1.0, 2.0]
    assert obs[:, 1].tolist() == [10.0, 11.0, 12.0]


def test_vec_env_step_and_auto_reset(vec: VecEnv) -> None:
    vec.reset(seeds=[0, 0, 0])
    actions = np.tile(np.array([0.3, 0.1], dtype=np.float32), (3, 1))
    for _ in range(4):
        obs, rewards, dones, infos = vec.step(actions)
    assert dones.tolist() == [True, True, True]
    assert rewards.tolist() == pytest.approx([0.4, 0.4, 0.4])
    assert all(info["episode"]["length"] == 4 for info in infos)
    assert obs[:, 1].tolist() == [-1.0, -1.0, -1.0]


def test_vec_env_rejects_bad_shapes(vec: VecEnv) -> None:
    with pytest.raises(ValueError):
        vec.step(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        vec.reset(seeds=[1, 2])


def test_vec_env_forwards_worker_errors(vec: VecEnv) -> None:
    with pytest.raises(RuntimeError, match="action out of range"):
        vec.step(np.full((3, 2), 9.0, dtype=np.float32))
    assert vec.reset(seeds=[1, 2, 3]).shape == (3, 3)


def test_vec_env_requires_an_environment() -> None:
    with pytest.raises(ValueError):
        VecEnv(make_fake_env, num_envs=0)


def test_set_shift_is_broadcast(vec: VecEnv) -> None:
    vec.set_shift(Shift(action_delay=1))
    assert vec.reset(seeds=[0, 0, 0]).shape == (3, 3)
