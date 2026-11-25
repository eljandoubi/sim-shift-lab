from __future__ import annotations

import numpy as np
import pytest

from simshift.physics import PhysicsShifter, cube_geom_names, pad_geom_names
from simshift.shifts import NOMINAL, Shift


class FakeModel:
    """The arrays and name lookups of a MuJoCo model, with five geoms and three bodies."""

    def __init__(self) -> None:
        self.geom_friction = np.array(
            [
                [1.0, 0.005, 0.0001],
                [1.0, 0.005, 0.0001],
                [2.0, 0.05, 0.0001],
                [2.0, 0.05, 0.0001],
                [0.6, 0.005, 0.0001],
            ]
        )
        self.body_mass = np.array([3.0, 0.07, 5.0])
        self.body_inertia = np.array([[0.2] * 3, [1.9e-5, 2.0e-5, 2.1e-5], [0.3] * 3])
        self._geoms = [
            "cube_g0",
            "cube_g0_vis",
            "finger1_pad_collision",
            "finger2_pad_collision",
            "table",
        ]
        self._bodies = ["world", "cube_main", "table"]
        self.ngeom = len(self._geoms)

    def geom_id2name(self, index: int) -> str:
        return self._geoms[index]

    def geom_name2id(self, name: str) -> int:
        return self._geoms.index(name)

    def body_name2id(self, name: str) -> int:
        return self._bodies.index(name)


def make_shifter(model: FakeModel, calls: list[int] | None = None) -> PhysicsShifter:
    hook = (lambda: calls.append(1)) if calls is not None else None
    return PhysicsShifter(model, cube_geoms=[0], pad_geoms=[2, 3], cube_body=1, on_mass_change=hook)


def test_geom_name_selection_skips_visual_and_non_pad_geoms() -> None:
    names = [
        "table_collision",
        "cube_g0",
        "cube_g0_vis",
        "gripper0_right_hand_collision",
        "gripper0_right_finger1_collision",
        "gripper0_right_finger1_pad_collision",
        "gripper0_right_finger2_pad_collision",
        "gripper0_right_finger2_visual",
    ]
    assert cube_geom_names(names) == ["cube_g0"]
    assert pad_geom_names(names) == [
        "gripper0_right_finger1_pad_collision",
        "gripper0_right_finger2_pad_collision",
    ]


def test_from_model_finds_cube_and_pad_geoms() -> None:
    shifter = PhysicsShifter.from_model(FakeModel())
    assert shifter.geoms.tolist() == [0, 2, 3]
    assert shifter.body == 1


def test_constructor_requires_geoms() -> None:
    with pytest.raises(ValueError):
        PhysicsShifter(FakeModel(), cube_geoms=[], pad_geoms=[2], cube_body=1)
    with pytest.raises(ValueError):
        PhysicsShifter(FakeModel(), cube_geoms=[0], pad_geoms=[], cube_body=1)


def test_friction_scales_cube_and_pads_sliding_column_only() -> None:
    model = FakeModel()
    before = model.geom_friction.copy()
    make_shifter(model).apply(Shift(friction_scale=2.0))
    np.testing.assert_allclose(model.geom_friction[[0, 2, 3], 0], before[[0, 2, 3], 0] * 2.0)
    np.testing.assert_allclose(model.geom_friction[:, 1:], before[:, 1:])
    np.testing.assert_allclose(model.geom_friction[[1, 4]], before[[1, 4]])


def test_mass_scales_mass_and_inertia_together() -> None:
    model = FakeModel()
    make_shifter(model).apply(Shift(cube_mass_scale=4.0))
    assert model.body_mass[1] == pytest.approx(0.07 * 4.0)
    np.testing.assert_allclose(model.body_inertia[1], np.array([1.9e-5, 2.0e-5, 2.1e-5]) * 4.0)
    assert model.body_mass[0] == 3.0 and model.body_mass[2] == 5.0


def test_applying_twice_does_not_compound() -> None:
    model = FakeModel()
    shifter = make_shifter(model)
    shifter.apply(Shift(friction_scale=2.0, cube_mass_scale=2.0))
    shifter.apply(Shift(friction_scale=2.0, cube_mass_scale=2.0))
    assert model.geom_friction[0, 0] == pytest.approx(2.0)
    assert model.body_mass[1] == pytest.approx(0.14)


def test_restore_is_exact_after_several_shifts() -> None:
    model = FakeModel()
    friction, mass, inertia = (
        model.geom_friction.copy(),
        model.body_mass.copy(),
        model.body_inertia.copy(),
    )
    shifter = make_shifter(model)
    for shift in (Shift(friction_scale=0.25), Shift(cube_mass_scale=8.0), Shift(0.5, 3.0)):
        shifter.apply(shift)
    shifter.restore()
    assert np.array_equal(model.geom_friction, friction)
    assert np.array_equal(model.body_mass, mass)
    assert np.array_equal(model.body_inertia, inertia)


def test_mass_hook_runs_only_when_the_mass_scale_changes() -> None:
    calls: list[int] = []
    shifter = make_shifter(FakeModel(), calls)
    shifter.apply(Shift(friction_scale=2.0))
    assert calls == []
    shifter.apply(Shift(cube_mass_scale=2.0))
    shifter.apply(Shift(cube_mass_scale=2.0, friction_scale=0.5))
    assert len(calls) == 1
    shifter.restore()
    assert len(calls) == 2


def test_nominal_apply_leaves_the_model_untouched() -> None:
    model = FakeModel()
    before = model.geom_friction.copy()
    make_shifter(model).apply(NOMINAL)
    assert np.array_equal(model.geom_friction, before)
