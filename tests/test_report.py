from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from simshift.failure_modes import LABELS
from simshift.files import write_json
from simshift.report import (
    POLICY_FAMILIES,
    SHORT_TITLES,
    TITLES,
    CampaignData,
    build_sections,
    difference,
    difference_table,
    failure_table,
    family_of,
    flow_steps_table,
    load_campaign,
    pilot_table,
    plot_failures,
    plot_flow_steps,
    plot_success,
    rate,
    replace_section,
    success_tables,
    verdict_text,
    verdicts,
)
from simshift.shifts import grid_cells

SEEDS, EPISODES = 3, 20


def episodes(success_count: int, failure: str = "never_touched") -> list[dict[str, Any]]:
    return [
        {
            "seed": 100_000 + i,
            "success": i < success_count,
            "first_success_step": 10 if i < success_count else None,
            "failure_mode": None if i < success_count else failure,
        }
        for i in range(EPISODES)
    ]


def write_eval(results: Path, policy: str, successes: dict[str, int]) -> None:
    cells = {
        name: {"shift": shift.to_dict(), "episodes": episodes(successes.get(name, EPISODES))}
        for name, shift in grid_cells().items()
    }
    write_json(results / f"eval-{policy}.json", {"policy": policy, "cells": cells})


def write_campaign(results: Path, nominal_ppo_fails: tuple[str, ...] = ()) -> None:
    """Every policy succeeds in every episode, except nominal PPO in the cells listed."""
    results.mkdir(parents=True, exist_ok=True)
    for family in POLICY_FAMILIES:
        for seed in range(SEEDS):
            low = dict.fromkeys(nominal_ppo_fails, 0) if family == "ppo-nominal" else {}
            write_eval(results, f"{family}-s{seed}", low)
    write_eval(results, "expert", {})
    for size in (50, 200):
        for seed in range(SEEDS):
            by_k = {str(k): episodes(10 + k) for k in (1, 4)}
            write_json(
                results / f"ablate-bc-flow-n{size}-s{seed}.json",
                {"policy": f"bc-flow-n{size}-s{seed}", "episodes_by_k": by_k},
            )


FAILING = ("friction_0.25", "friction_4", "mass_8", "mass_32")


@pytest.fixture
def data(tmp_path: Path) -> CampaignData:
    write_campaign(tmp_path, nominal_ppo_fails=FAILING)
    return load_campaign(tmp_path)


def test_family_names_drop_the_seed() -> None:
    assert family_of("ppo-dr-s3") == "ppo-dr"
    assert family_of("bc-mse-n50-s12") == "bc-mse-n50"
    assert family_of("expert") == "expert"


def test_loading_groups_seeds_into_rows(data: CampaignData) -> None:
    assert data.success["ppo-dr"]["nominal"].shape == (SEEDS, EPISODES)
    assert data.success["expert"]["nominal"].shape == (1, EPISODES)
    assert data.success["ppo-nominal"]["friction_4"].sum() == 0
    assert data.failures["ppo-nominal"]["friction_4"]["never_touched"] == SEEDS * EPISODES
    assert data.ablation["bc-flow-n50"][4].shape == (SEEDS, EPISODES)
    assert data.families() == [*POLICY_FAMILIES, "expert"]


def test_rate_and_difference_use_the_stored_outcomes(data: CampaignData) -> None:
    assert rate(data, "ppo-dr", "nominal").mean == 1.0
    assert rate(data, "ppo-nominal", "mass_8").mean == 0.0
    gap = difference(data, "ppo-dr", "ppo-nominal", "mass_8")
    assert gap.mean == 1.0 and gap.excludes_zero()
    assert not difference(data, "ppo-dr", "ppo-nominal", "delay_3").excludes_zero()


def test_success_tables_list_every_family_and_star_the_untrained_levels(
    data: CampaignData,
) -> None:
    text = success_tables(data)
    for title in ("Friction scale", "Cube mass scale", "Action delay", "Action noise"):
        assert title in text
    assert "Observation noise" in text
    assert "| Policy | 0.05* | 0.25 | 1 | 4 | 16* |" in text
    assert "| Policy | 0.5 | 1 | 8 | 32 | 64* |" in text
    one, zero = "1.00 (1.00, 1.00)", "0.00 (0.00, 0.00)"
    assert f"| PPO | {one} | {zero} | {one} | {zero} | {one} |" in text
    assert "Scripted expert (reference)" in text


def test_difference_table_bolds_the_intervals_that_exclude_zero(data: CampaignData) -> None:
    table = difference_table(data)
    rows = {line.split("|")[1].strip(): line for line in table.splitlines() if "|" in line}
    assert "**+1.00 (+1.00, +1.00)**" in rows["mass_8"]
    assert "**" not in rows["delay_3"]
    assert "uncorrected" in table


def test_verdicts_count_families_with_a_dr_gain(data: CampaignData) -> None:
    result = verdicts(data)
    assert result["dr_families_with_gain"] == ["friction", "mass"] and result["dr_claim_holds"]
    assert result["fm_vs_mse_n200_cells_with_gap"] == []
    assert result["nominal_success"]["ppo-dr"] == 1.0


def test_one_family_is_not_enough_for_the_dr_claim(tmp_path: Path) -> None:
    write_campaign(tmp_path, nominal_ppo_fails=("friction_4",))
    loaded = load_campaign(tmp_path)
    result = verdicts(loaded)
    assert result["dr_families_with_gain"] == ["friction"] and not result["dr_claim_holds"]
    assert "fails" in verdict_text(loaded)


def test_verdict_text_reports_all_three_falsifiers(data: CampaignData) -> None:
    text = verdict_text(data)
    assert "holds" in text and "does not matter" in text and "at least 0.90 at nominal" in text


def test_a_family_below_the_nominal_bar_is_named(tmp_path: Path) -> None:
    write_campaign(tmp_path, nominal_ppo_fails=("nominal",))
    loaded = load_campaign(tmp_path)
    assert "Families below 0.90 at nominal: PPO" in verdict_text(loaded)
    # the nominal cell is the nominal level of every family, but it is not a shift
    assert verdicts(loaded)["dr_families_with_gain"] == []


def test_a_gain_whose_interval_reaches_zero_does_not_count(tmp_path: Path) -> None:
    write_campaign(tmp_path)
    write_eval(tmp_path, "ppo-nominal-s0", {"friction_4": EPISODES - 1})
    loaded = load_campaign(tmp_path)
    gap = difference(loaded, "ppo-dr", "ppo-nominal", "friction_4")
    assert gap.mean > 0 and not gap.excludes_zero()
    assert verdicts(loaded)["dr_families_with_gain"] == []


def test_failure_table_sums_the_shifted_cells_only(data: CampaignData) -> None:
    lines = failure_table(data).splitlines()
    rows = {line.split("|")[1].strip(): line for line in lines[2:]}
    failed = len(FAILING) * SEEDS * EPISODES
    assert f"| {failed} | {failed} | 0 | 0 | 0 | 0 |" in rows["PPO"]
    assert "| 0 | 0 | 0 | 0 | 0 | 0 |" in rows["PPO + domain randomization"]
    assert len(lines[0].split("|")) == len(LABELS) + 4


def test_failures_in_the_nominal_cell_are_left_out_of_the_table(tmp_path: Path) -> None:
    write_campaign(tmp_path, nominal_ppo_fails=("nominal",))
    rows = failure_table(load_campaign(tmp_path)).splitlines()[2:]
    assert "| 0 | 0 | 0 | 0 | 0 | 0 |" in next(r for r in rows if r.startswith("| PPO |"))


def test_flow_steps_table_has_one_column_per_k(data: CampaignData) -> None:
    lines = flow_steps_table(data).splitlines()
    assert lines[0] == "| Demonstrations | K=1 | K=4 |"
    assert [line.split("|")[1].strip() for line in lines[2:]] == ["200", "50"]


def test_figures_are_written_as_png(data: CampaignData, tmp_path: Path) -> None:
    for plot, name in (
        (plot_success, "a.png"),
        (plot_failures, "b.png"),
        (plot_flow_steps, "c.png"),
    ):
        plot(data, tmp_path / name)
        assert (tmp_path / name).read_bytes()[:4] == b"\x89PNG"


def test_every_policy_has_its_own_short_name() -> None:
    assert set(SHORT_TITLES) == set(TITLES)
    assert len(set(SHORT_TITLES.values())) == len(SHORT_TITLES)


def test_failure_chart_gives_each_bar_its_own_name(
    data: CampaignData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    original = plt.Figure.savefig
    seen: list[str] = []

    def spy(self: Any, *args: Any, **kwargs: Any) -> None:
        seen.extend(label.get_text() for label in self.axes[0].get_xticklabels())
        original(self, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", spy)
    plot_failures(data, tmp_path / "b.png")
    assert len(seen) == len(data.families())
    assert len(set(seen)) == len(seen)


def test_sections_without_a_campaign_say_so(tmp_path: Path) -> None:
    sections = build_sections(tmp_path, tmp_path / "figs")
    assert "not been run" in sections["campaign"] and "| Pilot |" in sections["pilots"]


def test_sections_with_a_campaign_link_their_figures(tmp_path: Path) -> None:
    write_campaign(tmp_path / "full", nominal_ppo_fails=("friction_4", "mass_8"))
    sections = build_sections(tmp_path, tmp_path / "figs")
    campaign = sections["campaign"]
    assert "success_vs_shift.png" in campaign and "flow_steps.png" in campaign
    assert "Falsifiers" in campaign and (tmp_path / "figs" / "failure_modes.png").exists()


def pilot_record(name: str, kind: str, successes: int, **extra: Any) -> dict[str, Any]:
    detail = [{"success": i < successes} for i in range(50)]
    return {
        "name": name,
        "kind": kind,
        "variant": "b",
        "seed": 1,
        "eval": {"episodes_detail": detail},
        **extra,
    }


def test_pilot_table_describes_each_pilot_and_lists_ppo_first(tmp_path: Path) -> None:
    ppo = {"ppo": {"total_steps": 600_000, "num_envs": 6, "init_log_std": 0.0}}
    bc = {
        "bc": {"kind": "flow", "train_steps": 8000, "horizon": 8, "execute": 4, "normalize": True},
        "demonstrations": {"count": 50},
        "expert_success_rate": 1.0,
    }
    raw = {
        "bc": {"kind": "mse", "train_steps": 120, "horizon": 1, "execute": 1, "normalize": False},
        "demonstrations": {"count": 200},
        "expert_success_rate": 1.0,
    }
    write_json(tmp_path / "bc_a.json", pilot_record("a", "bc_pilot", 46, **bc))
    write_json(tmp_path / "bc_z.json", pilot_record("z", "bc_pilot", 40, **raw))
    write_json(tmp_path / "ppo_b1.json", pilot_record("b1", "ppo_pilot", 50, **ppo))
    ranges = {
        "friction_range": [0.3, 3.0],
        "mass_range": [0.5, 4.0],
        "delays": [0, 1, 2],
        "action_noise_max": 0.2,
        "obs_noise_max": 0.01,
    }
    dr = {**ppo, "randomization": ranges}
    write_json(tmp_path / "ppo_dr.json", pilot_record("dr", "ppo_pilot", 48, **dr))
    write_json(tmp_path / "expert_e.json", pilot_record("e", "expert_pilot", 42))
    noisy = pilot_record("n", "expert_pilot", 0, shift={"obs_noise_std": 0.005})
    write_json(tmp_path / "expert_n.json", noisy)
    rows = pilot_table(tmp_path).splitlines()
    assert rows[2].startswith("| b1 | PPO | b | 600k steps, 6 workers, initial std 1.00 | 1.00")
    assert rows[3].startswith("| dr | PPO | b | 600k steps, 6 workers, initial std 1.00, ")
    assert (
        "domain randomization (friction 0.3 to 3, mass 0.5 to 4, delay up to 2, "
        "action noise up to 0.2, observation noise up to 0.01 m) | 0.96"
    ) in rows[3]
    assert rows[4].startswith("| e | Scripted expert | b | no training | 0.84")
    assert rows[5].startswith(
        "| n | Scripted expert | b | no training, observation noise 0.005 m | 0.00"
    )
    assert rows[6].startswith("| a | BC-FM | b | 50 demos, 8000 steps | 0.92")
    assert rows[6].endswith("| 1.00 |")
    assert "| z | BC-MSE | b | 200 demos, 120 steps, chunk 1/1, raw inputs | 0.80" in rows[7]
    assert rows[-1].startswith("Training seed 1; 50 nominal evaluation episodes each")


def test_pilot_table_without_records_is_only_the_header(tmp_path: Path) -> None:
    assert pilot_table(tmp_path).splitlines()[0].startswith("| Pilot |")
    assert len(pilot_table(tmp_path).splitlines()) == 2


def test_replace_section_swaps_the_marked_text_only() -> None:
    readme = "intro\n<!-- tables:start -->\nold\n<!-- tables:end -->\noutro\n"
    out = replace_section(readme, "tables", "new\nlines")
    assert out == "intro\n<!-- tables:start -->\nnew\nlines\n<!-- tables:end -->\noutro\n"
    assert replace_section(out, "tables", "new\nlines") == out


def test_replace_section_needs_markers() -> None:
    with pytest.raises(ValueError):
        replace_section("no markers here", "tables", "x")


def test_tables_are_the_same_every_time(data: CampaignData) -> None:
    assert success_tables(data) == success_tables(data)
    assert difference_table(data) == difference_table(data)
    mean = np.mean([rate(data, "ppo-nominal", "nominal").mean])
    assert f"{mean:.2f}" in success_tables(data)
