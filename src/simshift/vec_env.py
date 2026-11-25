"""Subprocess vector environment: one simulator per process, lockstep steps, automatic reset."""

from __future__ import annotations

import multiprocessing as mp
import traceback
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from simshift.envs import LiftConfig, LiftEnv
from simshift.shifts import Randomization, Shift


def serve(conn: Connection, env: Any) -> None:
    """Answer commands on `conn` until "close". Finished episodes are reset in place.

    A step reply carries the new observation, the reward, the done flag and an info dict. When
    the episode ends, info also holds the last observation of the finished episode
    ("terminal_obs", needed to bootstrap time-limit truncations) and its summary ("episode").
    """
    episode_return, episode_length, episode_success = 0.0, 0, False
    while True:
        command, payload = conn.recv()
        try:
            if command == "spec":
                reply: Any = {
                    "obs_dim": env.obs_dim,
                    "action_dim": env.action_dim,
                    "action_low": env.action_low,
                    "action_high": env.action_high,
                }
            elif command == "reset":
                reply = env.reset(seed=payload)
                episode_return, episode_length, episode_success = 0.0, 0, False
            elif command == "step":
                obs, reward, done, info = env.step(payload)
                episode_return += reward
                episode_length += 1
                episode_success = episode_success or bool(info["success"])
                if done:
                    info["terminal_obs"] = obs
                    info["episode"] = {
                        "return": episode_return,
                        "length": episode_length,
                        "success": episode_success,
                    }
                    obs = env.reset()
                    episode_return, episode_length, episode_success = 0.0, 0, False
                reply = (obs, reward, done, info)
            elif command == "shift":
                env.set_shift(payload)
                reply = True
            elif command == "close":
                env.close()
                conn.send(("ok", True))
                return
            else:
                raise ValueError(f"unknown command {command!r}")
        except Exception:
            conn.send(("error", traceback.format_exc()))
        else:
            conn.send(("ok", reply))


def _worker(conn: Connection, env_fn: Callable[[int], Any], index: int) -> None:
    serve(conn, env_fn(index))


class VecEnv:
    """`num_envs` environments built by `env_fn(index)`, each in its own spawned process."""

    def __init__(
        self, env_fn: Callable[[int], Any], num_envs: int, start_method: str = "spawn"
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be at least 1")
        context = mp.get_context(start_method)
        self.num_envs = num_envs
        self._pipes: list[Connection] = []
        self._procs = []
        for index in range(num_envs):
            parent, child = context.Pipe()
            proc = context.Process(target=_worker, args=(child, env_fn, index), daemon=True)
            proc.start()
            child.close()
            self._pipes.append(parent)
            self._procs.append(proc)
        spec = self._ask(0, "spec")
        self.obs_dim: int = spec["obs_dim"]
        self.action_dim: int = spec["action_dim"]
        self.action_low: np.ndarray = spec["action_low"]
        self.action_high: np.ndarray = spec["action_high"]

    def reset(self, seeds: Sequence[int | None] | None = None) -> np.ndarray:
        seeds = [None] * self.num_envs if seeds is None else list(seeds)
        if len(seeds) != self.num_envs:
            raise ValueError("need one seed per environment")
        return np.stack(self._broadcast("reset", seeds))

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.num_envs, self.action_dim):
            raise ValueError(f"expected actions of shape {(self.num_envs, self.action_dim)}")
        replies = self._broadcast("step", list(actions))
        obs = np.stack([r[0] for r in replies])
        rewards = np.array([r[1] for r in replies], dtype=np.float32)
        dones = np.array([r[2] for r in replies], dtype=bool)
        return obs, rewards, dones, [r[3] for r in replies]

    def set_shift(self, shift: Shift) -> None:
        self._broadcast("shift", [shift] * self.num_envs)

    def close(self) -> None:
        for index in range(self.num_envs):
            try:
                self._ask(index, "close")
            except (BrokenPipeError, EOFError, RuntimeError):
                pass
        for proc in self._procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()

    def _ask(self, index: int, command: str, payload: Any = None) -> Any:
        self._pipes[index].send((command, payload))
        return self._unwrap(self._pipes[index].recv())

    def _broadcast(self, command: str, payloads: Sequence[Any]) -> list[Any]:
        for pipe, payload in zip(self._pipes, payloads, strict=True):
            pipe.send((command, payload))
        replies = [pipe.recv() for pipe in self._pipes]
        return [self._unwrap(reply) for reply in replies]

    @staticmethod
    def _unwrap(reply: tuple[str, Any]) -> Any:
        status, value = reply
        if status == "error":
            raise RuntimeError(f"environment process failed:\n{value}")
        return value


def make_lift_env(config: LiftConfig, randomization: Randomization | None, index: int) -> LiftEnv:
    return LiftEnv(replace(config, env_seed=config.env_seed + index), randomization)


def lift_vec_env(
    num_envs: int, config: LiftConfig, randomization: Randomization | None = None
) -> VecEnv:
    """Lift environments whose cube sizes differ by worker (env_seed + index)."""
    return VecEnv(partial(make_lift_env, config, randomization), num_envs)
