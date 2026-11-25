"""PPO for continuous control: Gaussian policy, GAE, clipped objective, running normalization."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from simshift.files import atomic_path
from simshift.obs import RunningNorm


@dataclass(frozen=True)
class PPOConfig:
    total_steps: int = 600_000
    num_envs: int = 6
    rollout_steps: int = 512
    epochs: int = 10
    minibatch_size: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    learning_rate: float = 3e-4
    lr_decay: bool = True
    max_grad_norm: float = 0.5
    hidden_dim: int = 256
    init_log_std: float = -1.0
    normalize_returns: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _linear(in_dim: int, out_dim: int, gain: float) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def _tower(in_dim: int, hidden: int, out_dim: int, out_gain: float) -> nn.Sequential:
    return nn.Sequential(
        _linear(in_dim, hidden, 2**0.5),
        nn.Tanh(),
        _linear(hidden, hidden, 2**0.5),
        nn.Tanh(),
        _linear(hidden, out_dim, out_gain),
    )


class ActorCritic(nn.Module):
    """Separate actor and critic networks; the action std is a free parameter."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: int, init_log_std: float) -> None:
        super().__init__()
        self.actor = _tower(obs_dim, hidden, action_dim, out_gain=0.01)
        self.critic = _tower(obs_dim, hidden, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


def compute_gae(
    rewards: np.ndarray,
    dones: np.ndarray,
    values: np.ndarray,
    last_value: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Advantages and returns for arrays of shape (steps, envs).

    dones[t] says the episode ended after step t, so nothing is carried over from t + 1.
    """
    advantages = np.zeros_like(rewards)
    carry = np.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        next_value = last_value if t == rewards.shape[0] - 1 else values[t + 1]
        alive = 1.0 - dones[t].astype(rewards.dtype)
        delta = rewards[t] + gamma * next_value * alive - values[t]
        carry = delta + gamma * lam * alive * carry
        advantages[t] = carry
    return advantages, advantages + values


def bootstrap_truncated(
    rewards: np.ndarray, dones: np.ndarray, terminal_values: np.ndarray, gamma: float
) -> np.ndarray:
    """Add the discounted value of the last state to episodes that ended on the time limit."""
    return rewards + gamma * np.where(dones, terminal_values, 0.0).astype(rewards.dtype)


def clipped_policy_loss(
    new_logp: torch.Tensor, old_logp: torch.Tensor, advantages: torch.Tensor, clip_coef: float
) -> torch.Tensor:
    ratio = torch.exp(new_logp - old_logp)
    clipped = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
    return -torch.min(ratio * advantages, clipped * advantages).mean()


class PPOPolicy:
    """The trained policy as the evaluation loop sees it: the mean action, clipped to the range."""

    def __init__(
        self, net: ActorCritic, obs_norm: RunningNorm, low: np.ndarray, high: np.ndarray
    ) -> None:
        self.net = net
        self.obs_norm = obs_norm
        self.low = low
        self.high = high

    def reset(self, seed: int | None = None) -> None:
        return None

    def act(self, obs: np.ndarray) -> np.ndarray:
        z = torch.from_numpy(self.obs_norm.normalize(obs))
        with torch.no_grad():
            mean = self.net.actor(z).numpy()
        return np.clip(mean, self.low, self.high)

    def save(self, path: Path) -> None:
        state = {
            "net": self.net.state_dict(),
            "obs_norm": self.obs_norm.state_dict(),
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "hidden": self.net.actor[0].out_features,
        }
        with atomic_path(path) as tmp:
            torch.save(state, tmp)

    @classmethod
    def load(cls, path: Path) -> PPOPolicy:
        state = torch.load(path, weights_only=True)
        obs_norm = RunningNorm.from_state_dict(state["obs_norm"])
        net = ActorCritic(obs_norm.dim, len(state["low"]), state["hidden"], init_log_std=0.0)
        net.load_state_dict(state["net"])
        low = np.asarray(state["low"], dtype=np.float32)
        return cls(net, obs_norm, low, np.asarray(state["high"], dtype=np.float32))


def train_ppo(
    vec_env: Any,
    config: PPOConfig,
    seed: int,
    log: Callable[[dict[str, float]], None] | None = None,
) -> tuple[PPOPolicy, list[dict[str, float]]]:
    """Train on `vec_env` (see VecEnv) and return the policy and one record per update."""
    seed_everything(seed)
    n_envs, n_steps = config.num_envs, config.rollout_steps
    obs_dim, action_dim = vec_env.obs_dim, vec_env.action_dim
    net = ActorCritic(obs_dim, action_dim, config.hidden_dim, config.init_log_std)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate, eps=1e-5)
    obs_norm = RunningNorm(obs_dim)
    return_norm = RunningNorm(1, clip=np.inf, min_std=1e-8)
    discounted = np.zeros(n_envs)
    num_updates = config.total_steps // (n_envs * n_steps)

    obs = vec_env.reset(seeds=[seed * 1000 + i for i in range(n_envs)])
    recent_return: deque[float] = deque(maxlen=100)
    recent_success: deque[float] = deque(maxlen=100)
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for update in range(num_updates):
        if config.lr_decay:
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * (1.0 - update / num_updates)

        buf_obs = np.zeros((n_steps, n_envs, obs_dim), dtype=np.float32)
        buf_act = np.zeros((n_steps, n_envs, action_dim), dtype=np.float32)
        buf_logp = np.zeros((n_steps, n_envs), dtype=np.float32)
        buf_value = np.zeros((n_steps, n_envs), dtype=np.float32)
        buf_reward = np.zeros((n_steps, n_envs), dtype=np.float32)
        buf_done = np.zeros((n_steps, n_envs), dtype=bool)

        for t in range(n_steps):
            obs_norm.update(obs)
            z = torch.from_numpy(obs_norm.normalize(obs))
            with torch.no_grad():
                dist = net.distribution(z)
                action = dist.sample()
                logp = dist.log_prob(action).sum(-1)
                value = net.value(z)
            next_obs, reward, done, infos = vec_env.step(
                np.clip(action.numpy(), vec_env.action_low, vec_env.action_high)
            )

            if config.normalize_returns:
                discounted = discounted * config.gamma + reward
                return_norm.update(discounted[:, None])
                reward = np.clip(reward / return_norm.std[0], -10.0, 10.0).astype(np.float32)
                discounted[done] = 0.0
            if done.any():
                terminal = np.stack([infos[i]["terminal_obs"] for i in np.flatnonzero(done)])
                with torch.no_grad():
                    terminal_value = net.value(torch.from_numpy(obs_norm.normalize(terminal)))
                full = np.zeros(n_envs, dtype=np.float32)
                full[done] = terminal_value.numpy()
                reward = bootstrap_truncated(reward, done, full, config.gamma)
                for i in np.flatnonzero(done):
                    recent_return.append(infos[i]["episode"]["return"])
                    recent_success.append(float(infos[i]["episode"]["success"]))

            buf_obs[t], buf_act[t] = z.numpy(), action.numpy()
            buf_logp[t], buf_value[t] = logp.numpy(), value.numpy()
            buf_reward[t], buf_done[t] = reward, done
            obs = next_obs

        with torch.no_grad():
            obs_norm.update(obs)
            last_value = net.value(torch.from_numpy(obs_norm.normalize(obs))).numpy()
        advantages, returns = compute_gae(
            buf_reward, buf_done, buf_value, last_value, config.gamma, config.gae_lambda
        )

        flat = {
            "obs": torch.from_numpy(buf_obs.reshape(-1, obs_dim)),
            "act": torch.from_numpy(buf_act.reshape(-1, action_dim)),
            "logp": torch.from_numpy(buf_logp.reshape(-1)),
            "adv": torch.from_numpy(advantages.reshape(-1)),
            "ret": torch.from_numpy(returns.reshape(-1)),
        }
        flat["adv"] = (flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-8)

        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip": []}
        batch = n_envs * n_steps
        for _ in range(config.epochs):
            order = torch.randperm(batch)
            for start in range(0, batch, config.minibatch_size):
                idx = order[start : start + config.minibatch_size]
                dist = net.distribution(flat["obs"][idx])
                new_logp = dist.log_prob(flat["act"][idx]).sum(-1)
                policy_loss = clipped_policy_loss(
                    new_logp, flat["logp"][idx], flat["adv"][idx], config.clip_coef
                )
                value_loss = 0.5 * ((net.value(flat["obs"][idx]) - flat["ret"][idx]) ** 2).mean()
                entropy = dist.entropy().sum(-1).mean()
                loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), config.max_grad_norm)
                optimizer.step()

                log_ratio = new_logp.detach() - flat["logp"][idx]
                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(((log_ratio.exp() - 1) - log_ratio).mean().item())
                stats["clip"].append(
                    ((log_ratio.exp() - 1).abs() > config.clip_coef).float().mean().item()
                )

        elapsed = time.perf_counter() - started
        record = {
            "update": update + 1,
            "steps": (update + 1) * batch,
            "mean_return": float(np.mean(recent_return)) if recent_return else 0.0,
            "success_rate": float(np.mean(recent_success)) if recent_success else 0.0,
            "action_std": float(net.log_std.detach().exp().mean()),
            "seconds": elapsed,
            **{key: float(np.mean(values)) for key, values in stats.items()},
        }
        history.append(record)
        if log is not None:
            log(record)

    policy = PPOPolicy(net, obs_norm, vec_env.action_low, vec_env.action_high)
    return policy, history
