from __future__ import annotations

from pathlib import Path

import pytest

from simshift.cli import build_parser
from simshift.files import read_json
from simshift.pilots import git_state, run_ppo_pilot
from simshift.ppo import PPOConfig


def test_pilot_defaults_follow_the_recipe() -> None:
    args = build_parser().parse_args(["pilot-ppo", "demo"])
    assert (args.variant, args.steps, args.num_envs) == ("b", 600_000, 6)
    assert (args.rollout_steps, args.epochs, args.minibatch) == (512, 10, 512)
    assert args.init_log_std == -1.0 and args.entropy == 0.0 and not args.no_lr_decay


def test_pilot_flags_switch_features_off() -> None:
    args = build_parser().parse_args(
        ["pilot-ppo", "demo", "--no-lr-decay", "--no-return-norm", "--variant", "standard"]
    )
    assert args.no_lr_decay and args.no_return_norm and args.variant == "standard"


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["pilot-ppo", "demo", "--variant", "c"])


def test_git_state_names_the_commit() -> None:
    state = git_state()
    assert set(state) == {"commit", "uncommitted_changes"}
    assert isinstance(state["uncommitted_changes"], bool)


@pytest.mark.slow
def test_ppo_pilot_writes_its_record(tmp_path: Path) -> None:
    config = PPOConfig(
        total_steps=256, num_envs=2, rollout_steps=64, epochs=1, minibatch_size=64, hidden_dim=16
    )
    result = run_ppo_pilot(
        "t", "b", config, seed=1, eval_episodes=1, out_dir=tmp_path, runs_dir=tmp_path
    )
    record = read_json(tmp_path / "ppo_t.json")
    assert record["eval"]["episodes"] == 1 and len(record["curve"]) == 2
    assert record["variant"] == "b" and (tmp_path / "t" / "ppo.pt").exists()
    assert result["name"] == "t"
