from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from simshift.obs import RunningNorm
from simshift.ppo import (
    ActorCritic,
    PPOConfig,
    PPOPolicy,
    bootstrap_truncated,
    clipped_policy_loss,
    compute_gae,
    seed_everything,
    train_ppo,
)


class ToyVec:
    """Constant observation, reward 1 - (a - 0.5)^2, episodes cut by a time limit."""

    obs_dim = 2
    action_dim = 1
    action_low = -np.ones(1, dtype=np.float32)
    action_high = np.ones(1, dtype=np.float32)

    def __init__(self, num_envs: int, horizon: int = 5) -> None:
        self.num_envs, self.horizon = num_envs, horizon
        self.t = np.zeros(num_envs, dtype=int)
        self.ret = np.zeros(num_envs)

    def _obs(self) -> np.ndarray:
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (self.num_envs, 1))

    def reset(self, seeds: Any = None) -> np.ndarray:
        self.t[:] = 0
        self.ret[:] = 0
        return self._obs()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        reward = 1.0 - (actions[:, 0] - 0.5) ** 2
        self.t += 1
        self.ret += reward
        done = self.t >= self.horizon
        infos: list[dict] = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            infos[i] = {
                "terminal_obs": self._obs()[i],
                "episode": {"return": self.ret[i], "length": self.horizon, "success": True},
            }
        self.t[done] = 0
        self.ret[done] = 0
        return self._obs(), reward.astype(np.float32), done, infos


def small_config(**changes: Any) -> PPOConfig:
    base = {
        "total_steps": 4 * 32 * 40,
        "num_envs": 4,
        "rollout_steps": 32,
        "epochs": 4,
        "minibatch_size": 64,
        "hidden_dim": 32,
        "learning_rate": 3e-3,
        "init_log_std": -1.6,
    }
    return PPOConfig(**{**base, **changes})


def test_gae_matches_a_hand_computed_example() -> None:
    rewards = np.array([[1.0], [2.0]], dtype=np.float32)
    dones = np.array([[False], [True]])
    values = np.array([[0.5], [0.25]], dtype=np.float32)
    adv, ret = compute_gae(rewards, dones, values, np.array([9.0], dtype=np.float32), 0.9, 0.8)
    last = 2.0 - 0.25
    first = (1.0 + 0.9 * 0.25 - 0.5) + 0.9 * 0.8 * last
    np.testing.assert_allclose(adv[:, 0], [first, last], atol=1e-6)
    np.testing.assert_allclose(ret[:, 0], adv[:, 0] + values[:, 0], atol=1e-6)


def test_gae_bootstraps_from_the_last_value_when_the_rollout_is_cut() -> None:
    rewards = np.array([[1.0]], dtype=np.float32)
    adv, _ = compute_gae(
        rewards,
        np.array([[False]]),
        np.array([[0.2]], dtype=np.float32),
        np.array([3.0], dtype=np.float32),
        0.5,
        0.95,
    )
    assert adv[0, 0] == pytest.approx(1.0 + 0.5 * 3.0 - 0.2)


def test_gae_stops_at_an_episode_boundary() -> None:
    rewards = np.array([[1.0], [5.0]], dtype=np.float32)
    values = np.array([[0.2], [0.3]], dtype=np.float32)
    adv, _ = compute_gae(
        rewards, np.array([[True], [False]]), values, np.array([0.1], dtype=np.float32), 0.99, 0.95
    )
    assert adv[0, 0] == pytest.approx(1.0 - 0.2)


def test_gae_with_lambda_one_is_the_discounted_return_minus_the_value() -> None:
    rewards = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    values = np.array([[0.4], [0.3], [0.2]], dtype=np.float32)
    adv, _ = compute_gae(
        rewards, np.zeros((3, 1), bool), values, np.array([0.5], np.float32), 0.9, 1.0
    )
    expected = 1.0 + 0.9 * 2.0 + 0.81 * 3.0 + 0.729 * 0.5 - 0.4
    assert adv[0, 0] == pytest.approx(expected, rel=1e-5)


def test_gae_handles_each_environment_independently() -> None:
    rewards = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    dones = np.array([[True, False], [False, False]])
    values = np.zeros((2, 2), dtype=np.float32)
    adv, _ = compute_gae(rewards, dones, values, np.zeros(2, np.float32), 0.9, 1.0)
    assert adv[0].tolist() == pytest.approx([1.0, 1.9])


def test_bootstrap_truncated_adds_the_discounted_terminal_value_where_done() -> None:
    rewards = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    out = bootstrap_truncated(
        rewards, np.array([True, False, True]), np.array([10.0, 99.0, 20.0], np.float32), 0.5
    )
    assert out.tolist() == [6.0, 1.0, 11.0]


def policy_gradient(new: float, old: float, adv: float, clip: float = 0.2) -> float:
    new_logp = torch.tensor([new], requires_grad=True)
    clipped_policy_loss(new_logp, torch.tensor([old]), torch.tensor([adv]), clip).backward()
    return float(new_logp.grad)


def test_clipped_loss_pushes_the_probability_of_good_actions_up() -> None:
    assert policy_gradient(0.0, 0.0, 1.0) < 0.0
    assert policy_gradient(0.0, 0.0, -1.0) > 0.0


def test_clipped_loss_stops_pushing_beyond_the_clip_range() -> None:
    assert policy_gradient(1.0, 0.0, 1.0) == 0.0
    assert policy_gradient(-1.0, 0.0, -1.0) == 0.0
    assert policy_gradient(1.0, 0.0, -1.0) != 0.0


def test_actor_critic_starts_with_a_quiet_actor_and_separate_networks() -> None:
    seed_everything(0)
    net = ActorCritic(6, 3, 32, init_log_std=-1.0)
    out = net.distribution(torch.randn(50, 6))
    assert out.mean.abs().max() < 0.2
    assert out.stddev[0].tolist() == pytest.approx([float(np.exp(-1.0))] * 3, rel=1e-5)
    actor_ids = {id(p) for p in net.actor.parameters()}
    assert not actor_ids & {id(p) for p in net.critic.parameters()}


def test_policy_acts_with_the_clipped_mean_and_replays() -> None:
    seed_everything(1)
    net = ActorCritic(3, 2, 16, init_log_std=0.0)
    net.actor[-1].bias.data[:] = torch.tensor([5.0, -0.25])
    policy = PPOPolicy(net, RunningNorm(3), -np.ones(2, np.float32), np.ones(2, np.float32))
    policy.reset(seed=3)
    action = policy.act(np.zeros(3, dtype=np.float32))
    assert action[0] == 1.0 and abs(action[1] + 0.25) < 0.2
    np.testing.assert_array_equal(action, policy.act(np.zeros(3, dtype=np.float32)))


def test_save_and_load_give_the_same_actions(tmp_path: Path) -> None:
    policy, _ = train_ppo(ToyVec(2), small_config(total_steps=2 * 32 * 2, num_envs=2), seed=0)
    path = tmp_path / "ppo.pt"
    policy.save(path)
    loaded = PPOPolicy.load(path)
    for probe in (np.array([1.0, 0.0]), np.array([0.3, -2.0])):
        np.testing.assert_array_equal(
            policy.act(probe.astype(np.float32)), loaded.act(probe.astype(np.float32))
        )


def test_training_finds_the_best_action_and_logs_every_update() -> None:
    records: list[dict[str, float]] = []
    policy, history = train_ppo(ToyVec(4), small_config(), seed=3, log=records.append)
    assert len(history) == 40 and records == history
    assert history[-1]["steps"] == 4 * 32 * 40
    assert abs(float(policy.act(np.array([1.0, 0.0], dtype=np.float32))[0]) - 0.5) < 0.1
    assert history[-1]["mean_return"] > history[0]["mean_return"]
    assert history[-1]["action_std"] < history[0]["action_std"]


def test_training_is_reproducible_for_a_seed() -> None:
    config = small_config(total_steps=4 * 32 * 6)
    first, hist_a = train_ppo(ToyVec(4), config, seed=5)
    second, hist_b = train_ppo(ToyVec(4), config, seed=5)
    probe = np.array([1.0, 0.0], dtype=np.float32)
    np.testing.assert_array_equal(first.act(probe), second.act(probe))
    assert [r["policy_loss"] for r in hist_a] == [r["policy_loss"] for r in hist_b]


def test_time_limit_ends_are_bootstrapped_not_treated_as_terminal() -> None:
    config = small_config(total_steps=4 * 32 * 60, gamma=0.8, normalize_returns=False)
    policy, _ = train_ppo(ToyVec(4, horizon=5), config, seed=0)
    state = torch.from_numpy(policy.obs_norm.normalize(np.array([1.0, 0.0], dtype=np.float32)))
    # A bootstrapped value tends to 1 / (1 - gamma) = 5; a cut read as terminal gives about 2.3.
    assert float(policy.net.value(state).detach()) > 4.0
