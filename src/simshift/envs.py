"""Robosuite Lift wrapper: task variants, seeded resets, shifts and per-step diagnostics."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from simshift.obs import OBS_DIM, add_position_noise, observation_vector
from simshift.physics import PhysicsShifter
from simshift.shifts import NOMINAL, Randomization, Shift

STANDARD = "standard"
VARIANT_B = "b"
VARIANTS = (STANDARD, VARIANT_B)


@dataclass(frozen=True)
class LiftConfig:
    """Lift with a Panda arm.

    variant "standard": random cube yaw, 6-DoF delta pose controller (7-dimensional action).
    variant "b": cube yaw fixed, position-only controller (4-dimensional action: xyz and gripper).
    env_seed fixes the cube size, which robosuite draws once when it builds the model.
    """

    variant: str = STANDARD
    horizon: int = 200
    control_freq: int = 20
    env_seed: int = 0
    reward_shaping: bool = True

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}, expected one of {VARIANTS}")

    @property
    def position_only(self) -> bool:
        return self.variant == VARIANT_B

    @property
    def action_dim(self) -> int:
        return 4 if self.position_only else 7

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def controller_config(position_only: bool) -> dict[str, Any]:
    from robosuite.controllers.composite.composite_controller_factory import (
        load_composite_controller_config,
    )

    config = load_composite_controller_config(controller="BASIC")
    right = config["body_parts"]["right"]
    config["body_parts"] = {"right": right}
    if position_only:
        right["type"] = "OSC_POSITION"
        right["output_max"] = right["output_max"][:3]
        right["output_min"] = right["output_min"][:3]
        right.pop("orientation_limits", None)
        right.pop("uncouple_pos_ori", None)
    return config


class DelayLine:
    """Executes each command `steps` control steps late; zeros fill the first steps."""

    def __init__(self, steps: int, action_dim: int) -> None:
        self._queue = deque(np.zeros(action_dim, dtype=np.float32) for _ in range(steps))

    def push(self, action: np.ndarray) -> np.ndarray:
        if not self._queue:
            return action
        self._queue.append(action.copy())
        return self._queue.popleft()


class LiftEnv:
    """Lift with a shift applied on top: delay, action noise, observation noise and physics.

    reset(seed) makes an episode reproducible: the cube placement, the robot start and every
    noise draw depend on the seed only, so two policies evaluated with the same seeds face the
    same episodes (paired design).
    """

    def __init__(
        self, config: LiftConfig | None = None, randomization: Randomization | None = None
    ) -> None:
        import mujoco
        import robosuite

        config = config or LiftConfig()
        self.config = config
        self.randomization = randomization
        self._env = robosuite.make(
            "Lift",
            robots="Panda",
            controller_configs=controller_config(config.position_only),
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            use_object_obs=True,
            reward_shaping=config.reward_shaping,
            control_freq=config.control_freq,
            horizon=config.horizon,
            hard_reset=False,
            ignore_done=False,
            seed=config.env_seed,
        )
        if config.variant == VARIANT_B:
            self._env.placement_initializer.rotation = 0.0
        low, high = self._env.action_spec
        self.action_low = low.astype(np.float32)
        self.action_high = high.astype(np.float32)
        self.action_dim = len(low)
        self.obs_dim = OBS_DIM

        model = self._env.sim.model
        scratch = mujoco.MjData(model._model)
        self._physics = PhysicsShifter.from_model(
            model, on_mass_change=lambda: mujoco.mj_setConst(model._model, scratch)
        )
        self._gripper = self._env.robots[0].gripper["right"]
        cube_half_height = float(model.geom_size[self._physics.geoms[0], 2])
        self.rest_height = float(self._env.table_offset[2]) + cube_half_height

        self.shift = NOMINAL
        self._delay = DelayLine(0, self.action_dim)
        self._cube_start_xy = np.zeros(2)
        self._noise_rng = np.random.default_rng([config.env_seed, 1])
        self._shift_rng = np.random.default_rng([config.env_seed, 2])

    @property
    def mujoco_model(self) -> Any:
        return self._env.sim.model

    def set_shift(self, shift: Shift) -> None:
        self.shift = shift
        self._physics.apply(shift)
        self._delay = DelayLine(shift.action_delay, self.action_dim)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._env.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
            self._noise_rng = np.random.default_rng([seed, 1])
            self._shift_rng = np.random.default_rng([seed, 2])
        raw = self._env.reset()
        if self.randomization is not None:
            self.set_shift(self.randomization.sample(self._shift_rng))
        else:
            self._delay = DelayLine(self.shift.action_delay, self.action_dim)
        self._cube_start_xy = np.array(raw["cube_pos"][:2])
        return self._observe(raw)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        command = np.asarray(action, dtype=np.float32).reshape(self.action_dim)
        command = self._delay.push(command)
        if self.shift.action_noise_std > 0:
            command = command + self._noise_rng.normal(
                0.0, self.shift.action_noise_std, self.action_dim
            )
        command = np.clip(command, self.action_low, self.action_high)
        raw, reward, done, _ = self._env.step(command)
        cube_pos = raw["cube_pos"]
        info = {
            "success": bool(self._env._check_success()),
            "cube_rise": float(cube_pos[2] - self.rest_height),
            "cube_offset": float(np.linalg.norm(cube_pos[:2] - self._cube_start_xy)),
            "touched": bool(self._env.check_contact(self._gripper, self._env.cube)),
        }
        return self._observe(raw), float(reward), bool(done), info

    def close(self) -> None:
        self._env.close()

    def _observe(self, raw: Any) -> np.ndarray:
        return observation_vector(
            add_position_noise(raw, self.shift.obs_noise_std, self._noise_rng)
        )
