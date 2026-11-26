"""Command line entry points: `simshift pilot-ppo` and friends."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from simshift.envs import VARIANTS
from simshift.imitation import KINDS, BCConfig
from simshift.ppo import PPOConfig
from simshift.shifts import Randomization, Shift


def _print_record(record: dict[str, float]) -> None:
    keys = ("update", "steps", "mean_return", "success_rate", "action_std", "approx_kl", "seconds")
    print(" ".join(f"{k}={record[k]:.4g}" for k in keys), flush=True)


def _print_loss(record: dict[str, float]) -> None:
    if record["step"] % 1000 == 0:
        print(f"step={record['step']:.0f} loss={record['loss']:.4g}", flush=True)


def _pilot_ppo(args: argparse.Namespace) -> None:
    from simshift.pilots import run_ppo_pilot

    config = PPOConfig(
        total_steps=args.steps,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        epochs=args.epochs,
        minibatch_size=args.minibatch,
        learning_rate=args.lr,
        lr_decay=not args.no_lr_decay,
        entropy_coef=args.entropy,
        init_log_std=args.init_log_std,
        hidden_dim=args.hidden,
        normalize_returns=not args.no_return_norm,
    )
    result = run_ppo_pilot(
        name=args.name,
        variant=args.variant,
        config=config,
        seed=args.seed,
        eval_episodes=args.eval_episodes,
        out_dir=Path(args.out_dir),
        runs_dir=Path(args.runs_dir),
        log=_print_record,
        randomization=Randomization() if args.domain_randomization else None,
    )
    print(json.dumps({k: result["eval"][k] for k in ("success_rate", "failure_modes")}), flush=True)


def _pilot_expert(args: argparse.Namespace) -> None:
    from simshift.pilots import run_expert_pilot

    result = run_expert_pilot(
        name=args.name,
        variant=args.variant,
        eval_episodes=args.eval_episodes,
        out_dir=Path(args.out_dir),
        shift=Shift(obs_noise_std=args.obs_noise),
    )
    print(json.dumps({k: result["eval"][k] for k in ("success_rate", "failure_modes")}), flush=True)


def _pilot_bc(args: argparse.Namespace) -> None:
    from simshift.pilots import run_bc_pilot

    config = BCConfig(
        kind=args.kind,
        horizon=args.horizon,
        execute=args.execute,
        hidden=args.hidden,
        layers=args.layers,
        train_steps=args.steps,
        batch_size=args.batch,
        learning_rate=args.lr,
        ema_decay=args.ema,
        flow_steps=args.flow_steps,
        normalize=not args.no_normalize,
    )
    result = run_bc_pilot(
        name=args.name,
        variant=args.variant,
        config=config,
        demos=args.demos,
        seed=args.seed,
        eval_episodes=args.eval_episodes,
        out_dir=Path(args.out_dir),
        runs_dir=Path(args.runs_dir),
        log=_print_loss,
    )
    summary = {k: result["eval"][k] for k in ("success_rate", "failure_modes")}
    print(json.dumps({**summary, "expert": result["expert_success_rate"]}), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="simshift", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    ppo = commands.add_parser("pilot-ppo", help="short PPO run on nominal physics")
    ppo.add_argument("name")
    ppo.add_argument("--variant", choices=VARIANTS, default="b")
    ppo.add_argument("--steps", type=int, default=600_000)
    ppo.add_argument("--num-envs", type=int, default=6)
    ppo.add_argument("--rollout-steps", type=int, default=512)
    ppo.add_argument("--epochs", type=int, default=10)
    ppo.add_argument("--minibatch", type=int, default=512)
    ppo.add_argument("--lr", type=float, default=3e-4)
    ppo.add_argument("--no-lr-decay", action="store_true")
    ppo.add_argument("--entropy", type=float, default=0.0)
    ppo.add_argument("--init-log-std", type=float, default=-1.0)
    ppo.add_argument("--hidden", type=int, default=256)
    ppo.add_argument("--no-return-norm", action="store_true")
    ppo.add_argument("--domain-randomization", action="store_true")
    ppo.add_argument("--seed", type=int, default=1)
    ppo.add_argument("--eval-episodes", type=int, default=50)
    ppo.add_argument("--out-dir", default="results/pilot")
    ppo.add_argument("--runs-dir", default="runs/pilot")
    ppo.set_defaults(handler=_pilot_ppo)

    expert = commands.add_parser("pilot-expert", help="the scripted expert on nominal episodes")
    expert.add_argument("name")
    expert.add_argument("--variant", choices=VARIANTS, default="b")
    expert.add_argument("--eval-episodes", type=int, default=50)
    expert.add_argument("--obs-noise", type=float, default=0.0, help="position noise std, meters")
    expert.add_argument("--out-dir", default="results/pilot")
    expert.set_defaults(handler=_pilot_expert)

    bc = commands.add_parser("pilot-bc", help="collect expert demonstrations and train one policy")
    bc.add_argument("name")
    bc.add_argument("--kind", choices=KINDS, default="mse")
    bc.add_argument("--variant", choices=VARIANTS, default="b")
    bc.add_argument("--demos", type=int, default=200)
    bc.add_argument("--steps", type=int, default=8000)
    bc.add_argument("--horizon", type=int, default=8)
    bc.add_argument("--execute", type=int, default=4)
    bc.add_argument("--hidden", type=int, default=256)
    bc.add_argument("--layers", type=int, default=3)
    bc.add_argument("--batch", type=int, default=256)
    bc.add_argument("--lr", type=float, default=1e-3)
    bc.add_argument("--ema", type=float, default=0.995)
    bc.add_argument("--flow-steps", type=int, default=8)
    bc.add_argument("--no-normalize", action="store_true")
    bc.add_argument("--seed", type=int, default=1)
    bc.add_argument("--eval-episodes", type=int, default=50)
    bc.add_argument("--out-dir", default="results/pilot")
    bc.add_argument("--runs-dir", default="runs/pilot")
    bc.set_defaults(handler=_pilot_bc)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    torch.set_num_threads(2)
    args.handler(args)


if __name__ == "__main__":
    main()
