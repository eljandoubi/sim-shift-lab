"""Command line entry points: `simshift pilot-ppo` and friends."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from simshift.envs import VARIANTS
from simshift.ppo import PPOConfig


def _print_record(record: dict[str, float]) -> None:
    keys = ("update", "steps", "mean_return", "success_rate", "action_std", "approx_kl", "seconds")
    print(" ".join(f"{k}={record[k]:.4g}" for k in keys), flush=True)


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
    )
    print(json.dumps({k: result["eval"][k] for k in ("success_rate", "failure_modes")}), flush=True)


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
    ppo.add_argument("--seed", type=int, default=1)
    ppo.add_argument("--eval-episodes", type=int, default=50)
    ppo.add_argument("--out-dir", default="results/pilot")
    ppo.add_argument("--runs-dir", default="runs/pilot")
    ppo.set_defaults(handler=_pilot_ppo)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    torch.set_num_threads(2)
    args.handler(args)


if __name__ == "__main__":
    main()
