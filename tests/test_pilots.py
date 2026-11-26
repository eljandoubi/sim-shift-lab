from __future__ import annotations

from pathlib import Path

import pytest

from simshift.cli import build_parser
from simshift.files import read_json
from simshift.imitation import BCConfig
from simshift.pilots import git_state, run_bc_pilot, run_expert_pilot, run_ppo_pilot
from simshift.ppo import PPOConfig
from simshift.shifts import Shift


def test_pilot_defaults_follow_the_recipe() -> None:
    args = build_parser().parse_args(["pilot-ppo", "demo"])
    assert (args.variant, args.steps, args.num_envs) == ("b", 600_000, 6)
    assert (args.rollout_steps, args.epochs, args.minibatch) == (512, 10, 512)
    assert args.init_log_std == -1.0 and args.entropy == 0.0 and not args.no_lr_decay
    assert not args.domain_randomization


def test_bc_pilot_defaults_match_the_config_defaults() -> None:
    args = build_parser().parse_args(["pilot-bc", "demo"])
    default = BCConfig()
    assert (args.kind, args.variant, args.demos) == ("mse", "b", 200)
    assert (args.horizon, args.execute) == (default.horizon, default.execute)
    assert (args.hidden, args.layers) == (default.hidden, default.layers)
    assert (args.steps, args.batch, args.lr) == (
        default.train_steps,
        default.batch_size,
        default.learning_rate,
    )
    assert (args.ema, args.flow_steps) == (default.ema_decay, default.flow_steps)
    assert not args.no_normalize


def test_bc_pilot_rejects_an_unknown_kind() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["pilot-bc", "demo", "--kind", "diffusion"])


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


@pytest.mark.slow
def test_bc_pilot_writes_its_record(tmp_path: Path) -> None:
    config = BCConfig(kind="mse", train_steps=20, hidden=16, layers=1, batch_size=16)
    result = run_bc_pilot(
        "t", "b", config, demos=2, seed=1, eval_episodes=1, out_dir=tmp_path, runs_dir=tmp_path
    )
    record = read_json(tmp_path / "bc_t.json")
    assert record["demonstrations"]["count"] == 2 and record["eval"]["episodes"] == 1
    assert record["expert_success_rate"] in (0.0, 1.0) and (tmp_path / "t" / "bc.pt").exists()
    assert result["kind"] == "bc_pilot" and len(record["curve"]) == 1


def test_expert_pilot_defaults() -> None:
    args = build_parser().parse_args(["pilot-expert", "demo"])
    assert (args.variant, args.eval_episodes, args.out_dir) == ("b", 50, "results/pilot")
    assert args.obs_noise == 0.0


@pytest.mark.slow
def test_expert_pilot_writes_its_record(tmp_path: Path) -> None:
    shift = Shift(obs_noise_std=0.002)
    result = run_expert_pilot("t", "b", eval_episodes=2, out_dir=tmp_path, shift=shift)
    record = read_json(tmp_path / "expert_t.json")
    assert record["kind"] == "expert_pilot" and record["eval"]["episodes"] == 2
    assert record["shift"]["obs_noise_std"] == 0.002
    assert len(record["eval"]["episodes_detail"]) == 2 and result["name"] == "t"
