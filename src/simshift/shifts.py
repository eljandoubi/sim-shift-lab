"""Shift definitions: five perturbation families, their test levels and the training ranges."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# The levels and the randomization ranges below were set after probing one nominal PPO checkpoint
# on many more levels (scripts/range_probe.py, results/pilot/range_probe.json). The cube is
# light, so friction never matters and mass only far above nominal; delay and noise do matter.
FRICTION_LEVELS = (0.05, 0.25, 1.0, 4.0, 16.0)
MASS_LEVELS = (0.5, 1.0, 8.0, 32.0, 64.0)
DELAY_LEVELS = (0, 1, 3, 5, 8)
ACTION_NOISE_LEVELS = (0.0, 0.1, 0.5, 1.0, 1.5)
OBS_NOISE_LEVELS = (0.0, 0.002, 0.005, 0.03, 0.1)


@dataclass(frozen=True)
class Shift:
    """One simulator condition, expressed relative to the nominal one.

    friction_scale: multiplies the sliding friction of the cube and of the finger pads.
    cube_mass_scale: multiplies the cube mass and its inertia.
    action_delay: control steps between the policy command and its execution.
    action_noise_std: std of Gaussian noise on the normalized action.
    obs_noise_std: std (in meters) of Gaussian noise on the end-effector and cube positions.
    """

    friction_scale: float = 1.0
    cube_mass_scale: float = 1.0
    action_delay: int = 0
    action_noise_std: float = 0.0
    obs_noise_std: float = 0.0

    def __post_init__(self) -> None:
        if self.friction_scale <= 0 or self.cube_mass_scale <= 0:
            raise ValueError("friction and mass scales must be positive")
        if self.action_delay < 0 or int(self.action_delay) != self.action_delay:
            raise ValueError("action_delay must be a non-negative integer")
        if self.action_noise_std < 0 or self.obs_noise_std < 0:
            raise ValueError("noise levels must be non-negative")

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, float | int]) -> Shift:
        return cls(**data)


NOMINAL = Shift()

FAMILIES: dict[str, tuple[str, tuple[float, ...]]] = {
    "friction": ("friction_scale", FRICTION_LEVELS),
    "mass": ("cube_mass_scale", MASS_LEVELS),
    "delay": ("action_delay", DELAY_LEVELS),
    "action_noise": ("action_noise_std", ACTION_NOISE_LEVELS),
    "obs_noise": ("obs_noise_std", OBS_NOISE_LEVELS),
}


def family_shift(family: str, level: float) -> Shift:
    """The shift that changes one family to `level` and leaves the others nominal."""
    field, _ = FAMILIES[family]
    value = int(level) if field == "action_delay" else float(level)
    return Shift(**{field: value})


def cell_name(family: str, level: float) -> str:
    field, _ = FAMILIES[family]
    if level == getattr(NOMINAL, field):
        return "nominal"
    return f"{family}_{level:g}"


def grid_cells() -> dict[str, Shift]:
    """The nominal cell, then every non-nominal level of every family on its own."""
    cells: dict[str, Shift] = {"nominal": NOMINAL}
    for family, (_, levels) in FAMILIES.items():
        for level in levels:
            name = cell_name(family, level)
            if name != "nominal":
                cells[name] = family_shift(family, level)
    return cells


@dataclass(frozen=True)
class Randomization:
    """Per-episode training ranges for domain randomization."""

    friction_range: tuple[float, float] = (0.1, 10.0)
    mass_range: tuple[float, float] = (0.5, 32.0)
    delays: tuple[int, ...] = (0, 1, 2, 3, 4)
    action_noise_max: float = 0.5
    obs_noise_max: float = 0.03

    def sample(self, rng: np.random.Generator) -> Shift:
        friction = float(np.exp(rng.uniform(*np.log(self.friction_range))))
        mass = float(np.exp(rng.uniform(*np.log(self.mass_range))))
        delay = int(rng.choice(self.delays))
        return Shift(
            friction_scale=friction,
            cube_mass_scale=mass,
            action_delay=delay,
            action_noise_std=float(rng.uniform(0.0, self.action_noise_max)),
            obs_noise_std=float(rng.uniform(0.0, self.obs_noise_max)),
        )

    def covers(self, family: str, level: float) -> bool:
        """True when a test level lies inside the training range of its family."""
        if family == "friction":
            return self.friction_range[0] <= level <= self.friction_range[1]
        if family == "mass":
            return self.mass_range[0] <= level <= self.mass_range[1]
        if family == "delay":
            return level in self.delays
        if family == "action_noise":
            return level <= self.action_noise_max
        return level <= self.obs_noise_max
