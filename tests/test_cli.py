from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from simshift import cli, pilots
from simshift.imitation import BCConfig
from simshift.ppo import PPOConfig
from simshift.shifts import Randomization, Shift


def fake_result() -> dict[str, Any]:
    return {"eval": {"success_rate": 0.5, "failure_modes": {"never_touched": 1}}}


def test_pilot_bc_hands_every_option_to_the_pilot(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def fake(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {**fake_result(), "expert_success_rate": 1.0}

    monkeypatch.setattr(pilots, "run_bc_pilot", fake)
    cli.main(
        ["pilot-bc", "x", "--kind", "flow", "--demos", "50", "--steps", "100", "--horizon", "6"]
        + ["--execute", "3", "--hidden", "32", "--layers", "2", "--batch", "16", "--lr", "0.01"]
        + ["--ema", "0.9", "--flow-steps", "4", "--no-normalize", "--seed", "7"]
        + ["--eval-episodes", "5", "--variant", "standard", "--out-dir", "o", "--runs-dir", "r"]
    )
    assert seen["config"] == BCConfig(
        kind="flow",
        horizon=6,
        execute=3,
        hidden=32,
        layers=2,
        train_steps=100,
        batch_size=16,
        learning_rate=0.01,
        ema_decay=0.9,
        flow_steps=4,
        normalize=False,
    )
    assert (seen["name"], seen["variant"], seen["demos"]) == ("x", "standard", 50)
    assert (seen["seed"], seen["eval_episodes"]) == (7, 5)
    assert (seen["out_dir"], seen["runs_dir"]) == (Path("o"), Path("r"))
    out = capsys.readouterr().out
    assert '"success_rate": 0.5' in out and '"expert": 1.0' in out


def test_pilot_ppo_hands_every_option_to_the_pilot(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def fake(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return fake_result()

    monkeypatch.setattr(pilots, "run_ppo_pilot", fake)
    cli.main(
        ["pilot-ppo", "p", "--steps", "1000", "--num-envs", "2", "--rollout-steps", "64"]
        + ["--epochs", "3", "--minibatch", "32", "--lr", "0.001", "--no-lr-decay"]
        + ["--entropy", "0.01", "--init-log-std", "-0.5", "--hidden", "16", "--no-return-norm"]
        + ["--seed", "4", "--eval-episodes", "6", "--out-dir", "o", "--runs-dir", "r"]
        + ["--domain-randomization"]
    )
    assert seen["randomization"] == Randomization()
    assert seen["config"] == PPOConfig(
        total_steps=1000,
        num_envs=2,
        rollout_steps=64,
        epochs=3,
        minibatch_size=32,
        learning_rate=0.001,
        lr_decay=False,
        entropy_coef=0.01,
        init_log_std=-0.5,
        hidden_dim=16,
        normalize_returns=False,
    )
    assert (seen["name"], seen["variant"], seen["seed"], seen["eval_episodes"]) == ("p", "b", 4, 6)
    assert callable(seen["log"]) and '"success_rate": 0.5' in capsys.readouterr().out


def test_pilot_expert_hands_its_options_to_the_pilot(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def fake(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return fake_result()

    monkeypatch.setattr(pilots, "run_expert_pilot", fake)
    argv = ["pilot-expert", "e", "--variant", "standard", "--eval-episodes", "9"]
    cli.main([*argv, "--obs-noise", "0.005"])
    assert seen == {
        "name": "e",
        "variant": "standard",
        "eval_episodes": 9,
        "out_dir": Path("results/pilot"),
        "shift": Shift(obs_noise_std=0.005),
    }
    assert "never_touched" in capsys.readouterr().out


def test_progress_lines_are_short_and_flush(capsys: pytest.CaptureFixture[str]) -> None:
    cli._print_record(
        {
            "update": 3,
            "steps": 9216,
            "mean_return": 12.5,
            "success_rate": 0.25,
            "action_std": 0.4,
            "approx_kl": 0.01,
            "seconds": 4.2,
        }
    )
    cli._print_loss({"step": 1000, "loss": 0.123456})
    cli._print_loss({"step": 1100, "loss": 0.1})
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("update=3 steps=9216 mean_return=12.5 success_rate=0.25")
    assert lines[1:] == ["step=1000 loss=0.1235"]


def test_a_command_is_required() -> None:
    with pytest.raises(SystemExit):
        cli.main([])
