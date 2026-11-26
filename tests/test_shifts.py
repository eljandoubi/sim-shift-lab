from __future__ import annotations

import numpy as np
import pytest

from simshift.shifts import (
    ACTION_NOISE_LEVELS,
    DELAY_LEVELS,
    FAMILIES,
    FRICTION_LEVELS,
    MASS_LEVELS,
    NOMINAL,
    OBS_NOISE_LEVELS,
    Randomization,
    Shift,
    cell_name,
    family_shift,
    grid_cells,
)


def test_levels_are_the_ones_the_study_was_designed_with() -> None:
    assert FRICTION_LEVELS == (0.05, 0.25, 1.0, 4.0, 16.0)
    assert MASS_LEVELS == (0.5, 1.0, 8.0, 32.0, 64.0)
    assert DELAY_LEVELS == (0, 1, 3, 5, 8)
    assert ACTION_NOISE_LEVELS == (0.0, 0.1, 0.5, 1.0, 1.5)
    assert OBS_NOISE_LEVELS == (0.0, 0.002, 0.005, 0.03, 0.1)


def test_default_shift_is_nominal() -> None:
    assert Shift() == NOMINAL
    assert NOMINAL.friction_scale == 1.0
    assert NOMINAL.cube_mass_scale == 1.0
    assert NOMINAL.action_delay == 0
    assert NOMINAL.action_noise_std == 0.0
    assert NOMINAL.obs_noise_std == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"friction_scale": 0.0},
        {"cube_mass_scale": -1.0},
        {"action_delay": -1},
        {"action_delay": 1.5},
        {"action_noise_std": -0.1},
        {"obs_noise_std": -0.01},
    ],
)
def test_shift_rejects_invalid_values(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Shift(**kwargs)


def test_shift_is_frozen() -> None:
    with pytest.raises(AttributeError):
        NOMINAL.friction_scale = 2.0  # type: ignore[misc]


def test_shift_dict_round_trip() -> None:
    shift = Shift(friction_scale=0.5, cube_mass_scale=4.0, action_delay=2, obs_noise_std=0.01)
    assert Shift.from_dict(shift.to_dict()) == shift


def test_family_shift_changes_one_field_only() -> None:
    shift = family_shift("mass", 8.0)
    assert shift == Shift(cube_mass_scale=8.0)
    delay = family_shift("delay", 3)
    assert delay.action_delay == 3
    assert isinstance(delay.action_delay, int)


def test_grid_has_nominal_plus_one_cell_per_non_nominal_level() -> None:
    cells = grid_cells()
    non_nominal = sum(len(levels) - 1 for _, levels in FAMILIES.values())
    assert len(cells) == 1 + non_nominal == 21
    assert cells["nominal"] == NOMINAL
    assert sum(shift == NOMINAL for shift in cells.values()) == 1


def test_grid_cells_vary_exactly_one_family() -> None:
    for name, shift in grid_cells().items():
        changed = [k for k, v in shift.to_dict().items() if v != getattr(NOMINAL, k)]
        assert len(changed) == (0 if name == "nominal" else 1)


def test_cell_names() -> None:
    assert cell_name("friction", 1.0) == "nominal"
    assert cell_name("friction", 0.25) == "friction_0.25"
    assert cell_name("mass", 8.0) == "mass_8"
    assert cell_name("delay", 3) == "delay_3"
    assert cell_name("action_noise", 0.5) == "action_noise_0.5"
    assert cell_name("obs_noise", 0.03) == "obs_noise_0.03"


def test_randomization_stays_inside_ranges() -> None:
    rand = Randomization()
    rng = np.random.default_rng(0)
    draws = [rand.sample(rng) for _ in range(3000)]
    friction = np.array([d.friction_scale for d in draws])
    mass = np.array([d.cube_mass_scale for d in draws])
    assert friction.min() >= 0.1 and friction.max() <= 10.0
    assert mass.min() >= 0.5 and mass.max() <= 32.0
    assert {d.action_delay for d in draws} == {0, 1, 2, 3, 4}
    assert max(d.action_noise_std for d in draws) <= 0.5
    assert max(d.obs_noise_std for d in draws) <= 0.03


def test_randomization_is_log_uniform() -> None:
    rand = Randomization()
    rng = np.random.default_rng(1)
    friction = np.array([rand.sample(rng).friction_scale for _ in range(4000)])
    assert np.median(friction) == pytest.approx(np.sqrt(0.1 * 10.0), rel=0.08)
    mass = np.array([rand.sample(rng).cube_mass_scale for _ in range(4000)])
    assert np.median(mass) == pytest.approx(np.sqrt(0.5 * 32.0), rel=0.08)


def test_randomization_replays_with_the_same_seed() -> None:
    rand = Randomization()
    first = rand.sample(np.random.default_rng(7))
    second = rand.sample(np.random.default_rng(7))
    assert first == second


def test_randomization_covers_inside_and_outside_levels() -> None:
    rand = Randomization()
    assert rand.covers("friction", 0.25) and rand.covers("friction", 4.0)
    assert not rand.covers("friction", 0.05) and not rand.covers("friction", 16.0)
    assert rand.covers("mass", 32.0) and not rand.covers("mass", 64.0)
    assert rand.covers("delay", 3) and not rand.covers("delay", 5)
    assert rand.covers("action_noise", 0.5) and not rand.covers("action_noise", 1.0)
    assert rand.covers("obs_noise", 0.03) and not rand.covers("obs_noise", 0.1)
