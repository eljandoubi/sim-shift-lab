"""Apply friction and mass shifts to a MuJoCo model and restore the nominal values."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from simshift.shifts import NOMINAL, Shift

CUBE_BODY = "cube_main"


def cube_geom_names(names: Sequence[str]) -> list[str]:
    return [name for name in names if "cube" in name and "vis" not in name]


def pad_geom_names(names: Sequence[str]) -> list[str]:
    return [name for name in names if "finger" in name and "pad" in name and "collision" in name]


class PhysicsShifter:
    """Scales the sliding friction of the cube and finger pads and the cube mass and inertia.

    Values are always computed from the nominal ones read at construction, so applying a shift
    twice does not compound and restoring is exact.
    """

    def __init__(
        self,
        model: Any,
        cube_geoms: Sequence[int],
        pad_geoms: Sequence[int],
        cube_body: int,
        on_mass_change: Callable[[], None] | None = None,
    ) -> None:
        if len(cube_geoms) == 0 or len(pad_geoms) == 0:
            raise ValueError("need at least one cube geom and one finger pad geom")
        self.model = model
        self.geoms = np.asarray([*cube_geoms, *pad_geoms], dtype=int)
        self.body = int(cube_body)
        self.nominal_friction = np.array(model.geom_friction[self.geoms, 0], dtype=np.float64)
        self.nominal_mass = float(model.body_mass[self.body])
        self.nominal_inertia = np.array(model.body_inertia[self.body], dtype=np.float64)
        self._on_mass_change = on_mass_change
        self._mass_scale = 1.0

    @classmethod
    def from_model(
        cls, model: Any, on_mass_change: Callable[[], None] | None = None
    ) -> PhysicsShifter:
        names = [model.geom_id2name(i) for i in range(model.ngeom)]
        names = [name for name in names if name]
        cubes, pads = cube_geom_names(names), pad_geom_names(names)
        return cls(
            model,
            [model.geom_name2id(name) for name in cubes],
            [model.geom_name2id(name) for name in pads],
            model.body_name2id(CUBE_BODY),
            on_mass_change,
        )

    def apply(self, shift: Shift) -> None:
        self.model.geom_friction[self.geoms, 0] = self.nominal_friction * shift.friction_scale
        scale = shift.cube_mass_scale
        self.model.body_mass[self.body] = self.nominal_mass * scale
        self.model.body_inertia[self.body] = self.nominal_inertia * scale
        if scale != self._mass_scale and self._on_mass_change is not None:
            self._on_mass_change()
        self._mass_scale = scale

    def restore(self) -> None:
        self.apply(NOMINAL)
