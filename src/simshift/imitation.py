"""Behavior cloning on action chunks: an MSE regressor and a conditional flow-matching policy."""

from __future__ import annotations

import copy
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

KINDS = ("mse", "flow")


@dataclass(frozen=True)
class BCConfig:
    """Both kinds share the chunking, the network size, the optimizer and the EMA.

    `normalize=False` feeds raw observations and actions to the network; it exists for the
    ablation that shows what standardizing them buys.
    """

    kind: str = "mse"
    horizon: int = 8
    execute: int = 4
    hidden: int = 256
    layers: int = 3
    train_steps: int = 8000
    batch_size: int = 256
    learning_rate: float = 1e-3
    ema_decay: float = 0.995
    flow_steps: int = 8
    normalize: bool = True

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not 1 <= self.execute <= self.horizon:
            raise ValueError("execute must be between 1 and horizon")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChunkData:
    obs: np.ndarray  # (n, obs_dim)
    chunks: np.ndarray  # (n, horizon, action_dim)


def build_chunks(
    observations: list[np.ndarray], actions: list[np.ndarray], horizon: int
) -> ChunkData:
    """One sample per step: the observation and the next `horizon` actions of the same episode.

    Near the end of an episode the last action is repeated, so no chunk crosses into another
    episode and every step of the demonstration is used.
    """
    obs_rows, chunk_rows = [], []
    for obs, act in zip(observations, actions, strict=True):
        if len(obs) != len(act):
            raise ValueError("an episode needs one action per observation")
        padded = np.concatenate([act, np.repeat(act[-1:], horizon - 1, axis=0)])
        windows = np.lib.stride_tricks.sliding_window_view(padded, horizon, axis=0)
        obs_rows.append(obs)
        chunk_rows.append(windows[: len(act)].transpose(0, 2, 1))
    return ChunkData(
        np.concatenate(obs_rows).astype(np.float32), np.concatenate(chunk_rows).astype(np.float32)
    )


def time_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(torch.linspace(0.0, float(np.log(1000.0)), half))
    angles = t * freqs
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def _mlp(in_dim: int, out_dim: int, hidden: int, layers: int) -> nn.Sequential:
    modules: list[nn.Module] = []
    width = in_dim
    for _ in range(layers):
        modules += [nn.Linear(width, hidden), nn.SiLU()]
        width = hidden
    modules.append(nn.Linear(width, out_dim))
    return nn.Sequential(*modules)


class MSENet(nn.Module):
    """Observation to a flattened action chunk."""

    def __init__(self, obs_dim: int, chunk_dim: int, config: BCConfig) -> None:
        super().__init__()
        self.net = _mlp(obs_dim, chunk_dim, config.hidden, config.layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class FlowNet(nn.Module):
    """Velocity of the straight path from noise to the action chunk, given the observation."""

    def __init__(self, obs_dim: int, chunk_dim: int, config: BCConfig, time_dim: int = 32) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.net = _mlp(obs_dim + chunk_dim + time_dim, chunk_dim, config.hidden, config.layers)

    def forward(self, obs: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, x, time_embedding(t, self.time_dim)], dim=-1))


def euler_sample(
    velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], noise: torch.Tensor, steps: int
) -> torch.Tensor:
    """Integrate dx/dt = velocity(x, t) from t = 0 to 1 with `steps` forward Euler steps."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    x = noise
    for k in range(steps):
        t = torch.full((x.shape[0], 1), k / steps)
        x = x + velocity(x, t) / steps
    return x


class EMA:
    """Exponential moving average of the weights, with a short warm-up."""

    def __init__(self, net: nn.Module, decay: float) -> None:
        self.decay = decay
        self.updates = 0
        self.shadow = copy.deepcopy(net).requires_grad_(False)

    def update(self, net: nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        with torch.no_grad():
            for shadow, param in zip(self.shadow.parameters(), net.parameters(), strict=True):
                shadow.lerp_(param, 1.0 - decay)


class BCModel:
    """A trained chunk predictor with the normalization it was trained with."""

    def __init__(
        self,
        config: BCConfig,
        net: nn.Module,
        obs_norm: RunningNorm,
        act_norm: RunningNorm,
        action_dim: int,
    ) -> None:
        self.config = config
        self.net = net.eval()
        self.obs_norm = obs_norm
        self.act_norm = act_norm
        self.action_dim = action_dim

    @torch.no_grad()
    def predict(
        self, obs: np.ndarray, generator: torch.Generator, flow_steps: int | None = None
    ) -> np.ndarray:
        """The next `horizon` actions for `obs`, shape (horizon, action_dim), inside [-1, 1]."""
        cfg = self.config
        z = torch.from_numpy(self.obs_norm.normalize(obs)).reshape(1, -1)
        if cfg.kind == "mse":
            chunk = self.net(z)
        else:
            noise = torch.randn((1, cfg.horizon * self.action_dim), generator=generator)
            chunk = euler_sample(
                lambda x, t: self.net(z, x, t), noise, flow_steps or cfg.flow_steps
            )
        flat = self.act_norm.denormalize(chunk.reshape(cfg.horizon, self.action_dim).numpy())
        return np.clip(flat, -1.0, 1.0)

    def save(self, path: Path) -> None:
        state = {
            "config": self.config.to_dict(),
            "net": self.net.state_dict(),
            "obs_norm": self.obs_norm.state_dict(),
            "act_norm": self.act_norm.state_dict(),
            "action_dim": self.action_dim,
        }
        with atomic_path(path) as tmp:
            torch.save(state, tmp)

    @classmethod
    def load(cls, path: Path) -> BCModel:
        state = torch.load(path, weights_only=True)
        config = BCConfig(**state["config"])
        obs_norm = RunningNorm.from_state_dict(state["obs_norm"])
        act_norm = RunningNorm.from_state_dict(state["act_norm"])
        net = _build_net(config, obs_norm.dim, state["action_dim"])
        net.load_state_dict(state["net"])
        return cls(config, net, obs_norm, act_norm, state["action_dim"])


def _build_net(config: BCConfig, obs_dim: int, action_dim: int) -> nn.Module:
    chunk_dim = config.horizon * action_dim
    if config.kind == "mse":
        return MSENet(obs_dim, chunk_dim, config)
    return FlowNet(obs_dim, chunk_dim, config)


def train_bc(
    data: ChunkData,
    config: BCConfig,
    seed: int,
    log: Callable[[dict[str, float]], None] | None = None,
) -> tuple[BCModel, list[dict[str, float]]]:
    """Fit the network on (observation, chunk) pairs; returns the EMA weights and the loss curve."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, horizon, action_dim = data.chunks.shape
    obs_norm = RunningNorm(data.obs.shape[1])
    act_norm = RunningNorm(action_dim, clip=np.inf, min_std=0.05)
    if config.normalize:
        obs_norm.update(data.obs)
        act_norm.update(data.chunks.reshape(-1, action_dim))

    obs = torch.from_numpy(obs_norm.normalize(data.obs))
    chunks = torch.from_numpy(act_norm.normalize(data.chunks)).reshape(n, -1)
    net = _build_net(config, obs.shape[1], action_dim)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.train_steps)
    ema = EMA(net, config.ema_decay)

    history: list[dict[str, float]] = []
    running: list[float] = []
    for step in range(1, config.train_steps + 1):
        idx = torch.from_numpy(rng.integers(0, n, size=config.batch_size))
        batch_obs, target = obs[idx], chunks[idx]
        if config.kind == "mse":
            loss = ((net(batch_obs) - target) ** 2).mean()
        else:
            noise = torch.randn_like(target)
            t = torch.rand(target.shape[0], 1)
            x_t = (1.0 - t) * noise + t * target
            loss = ((net(batch_obs, x_t, t) - (target - noise)) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        ema.update(net)
        running.append(loss.item())
        if step % 100 == 0 or step == config.train_steps:
            record = {"step": step, "loss": float(np.mean(running))}
            history.append(record)
            running = []
            if log is not None:
                log(record)
    return BCModel(config, ema.shadow, obs_norm, act_norm, action_dim), history


class ChunkPolicy:
    """Executes the first `execute` actions of each predicted chunk, then predicts again."""

    def __init__(self, model: BCModel, flow_steps: int | None = None) -> None:
        self.model = model
        self.flow_steps = flow_steps
        self._queue: deque[np.ndarray] = deque()
        self._generator = torch.Generator().manual_seed(0)

    def reset(self, seed: int | None = None) -> None:
        self._queue.clear()
        self._generator = torch.Generator().manual_seed(0 if seed is None else seed)

    def act(self, obs: np.ndarray) -> np.ndarray:
        if not self._queue:
            chunk = self.model.predict(obs, self._generator, self.flow_steps)
            self._queue.extend(chunk[: self.model.config.execute])
        return self._queue.popleft().astype(np.float32)
