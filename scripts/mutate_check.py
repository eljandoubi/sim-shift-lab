"""Apply hand-made faults one at a time to a copy of the sources and check that the tests fail.

Each fault changes one expression in one module. The original files are never touched: the
sources and the tests are copied to a temporary folder, the fault is written there, the tests
that should notice it run against the copy, and the file is restored before the next fault.
A fault counts as killed when pytest exits with code 1 (a test failed). Code 0 means the tests
missed it, and anything else means the copy did not run properly; both make this script exit
with a non-zero status.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Fault:
    name: str
    path: str
    old: str
    new: str
    tests: tuple[str, ...]


FAULTS = (
    Fault(
        "failure chart names its bars by the text before the comma",
        "src/simshift/report.py",
        "[SHORT_TITLES[p] for p in policies],",
        '[TITLES[p].split(",")[0] for p in policies],',
        ("tests/test_report.py",),
    ),
    Fault(
        "nominal level is no longer called nominal",
        "src/simshift/shifts.py",
        "if level == getattr(NOMINAL, field):",
        "if level != getattr(NOMINAL, field):",
        ("tests/test_shifts.py",),
    ),
    Fault(
        "delay grid ends at 9 instead of 8",
        "src/simshift/shifts.py",
        "DELAY_LEVELS = (0, 1, 3, 5, 8)",
        "DELAY_LEVELS = (0, 1, 3, 5, 9)",
        ("tests/test_shifts.py",),
    ),
    Fault(
        "delay 5 counted as inside the randomization range",
        "src/simshift/shifts.py",
        "return level in self.delays",
        "return level <= 5",
        ("tests/test_shifts.py",),
    ),
    Fault(
        "randomized mass is sampled linearly, not log-uniformly",
        "src/simshift/shifts.py",
        "mass = float(np.exp(rng.uniform(*np.log(self.mass_range))))",
        "mass = float(rng.uniform(*self.mass_range))",
        ("tests/test_shifts.py",),
    ),
    Fault(
        "mass shift leaves the inertia alone",
        "src/simshift/physics.py",
        "self.model.body_inertia[self.body] = self.nominal_inertia * scale",
        "self.model.body_inertia[self.body] = self.nominal_inertia",
        ("tests/test_physics.py",),
    ),
    Fault(
        "friction shifts compound instead of starting from the nominal value",
        "src/simshift/physics.py",
        "self.model.geom_friction[self.geoms, 0] = self.nominal_friction * shift.friction_scale",
        "self.model.geom_friction[self.geoms, 0] *= shift.friction_scale",
        ("tests/test_physics.py",),
    ),
    Fault(
        "finger pad geoms also match the arm collision geoms",
        "src/simshift/physics.py",
        'if "finger" in name and "pad" in name and "collision" in name',
        'if "finger" in name and "collision" in name',
        ("tests/test_physics.py",),
    ),
    Fault(
        "the delay line is one step too long",
        "src/simshift/envs.py",
        "for _ in range(steps))",
        "for _ in range(steps + 1))",
        (
            "tests/test_envs.py::test_delay_line_zero_steps_passes_through",
            "tests/test_envs.py::test_delay_line_returns_zeros_then_the_old_commands",
        ),
    ),
    Fault(
        "action noise uses the observation noise level",
        "src/simshift/envs.py",
        "0.0, self.shift.action_noise_std, self.action_dim",
        "0.0, self.shift.obs_noise_std, self.action_dim",
        ("tests/test_envs.py::test_action_noise_changes_the_run_but_replays_with_the_seed",),
    ),
    Fault(
        "observation noise misses the cube position",
        "src/simshift/obs.py",
        'POSITION_KEYS = ("robot0_eef_pos", "cube_pos")',
        'POSITION_KEYS = ("robot0_eef_pos",)',
        ("tests/test_obs.py",),
    ),
    Fault(
        "running variance drops the cross term of the parallel update",
        "src/simshift/obs.py",
        "delta**2 * self.count * len(rows) / total",
        "delta**2 * self.count / total",
        ("tests/test_obs.py",),
    ),
    Fault(
        "GAE forgets the lambda factor",
        "src/simshift/ppo.py",
        "carry = delta + gamma * lam * alive * carry",
        "carry = delta + gamma * alive * carry",
        ("tests/test_ppo.py",),
    ),
    Fault(
        "clipped objective takes the larger term",
        "src/simshift/ppo.py",
        "-torch.min(ratio * advantages, clipped * advantages).mean()",
        "-torch.max(ratio * advantages, clipped * advantages).mean()",
        ("tests/test_ppo.py",),
    ),
    Fault(
        "time-limit bootstrap forgets the discount",
        "src/simshift/ppo.py",
        "return rewards + gamma * np.where(dones, terminal_values, 0.0)",
        "return rewards + np.where(dones, terminal_values, 0.0)",
        ("tests/test_ppo.py",),
    ),
    Fault(
        "Euler steps are evaluated at the middle of the interval",
        "src/simshift/imitation.py",
        "t = torch.full((x.shape[0], 1), k / steps)",
        "t = torch.full((x.shape[0], 1), (k + 0.5) / steps)",
        ("tests/test_imitation.py",),
    ),
    Fault(
        "flow-matching target velocity has the wrong sign",
        "src/simshift/imitation.py",
        "loss = ((net(batch_obs, x_t, t) - (target - noise)) ** 2).mean()",
        "loss = ((net(batch_obs, x_t, t) - (noise - target)) ** 2).mean()",
        ("tests/test_imitation.py",),
    ),
    Fault(
        "chunks are padded with zeros instead of the last action",
        "src/simshift/imitation.py",
        "padded = np.concatenate([act, np.repeat(act[-1:], horizon - 1, axis=0)])",
        "padded = np.concatenate([act, np.zeros((horizon - 1, act.shape[1]))])",
        ("tests/test_imitation.py",),
    ),
    Fault(
        "EMA moves toward the weights with the decay as step",
        "src/simshift/imitation.py",
        "shadow.lerp_(param, 1.0 - decay)",
        "shadow.lerp_(param, decay)",
        ("tests/test_imitation.py",),
    ),
    Fault(
        "bootstrap interval is 90 percent wide",
        "src/simshift/stats.py",
        "np.quantile(replicates, [alpha / 2, 1 - alpha / 2])",
        "np.quantile(replicates, [alpha, 1 - alpha])",
        ("tests/test_stats.py",),
    ),
    Fault(
        "paired difference adds the two rates",
        "src/simshift/stats.py",
        "return _interval(a.mean() - b.mean(), replicates, alpha)",
        "return _interval(a.mean() + b.mean(), replicates, alpha)",
        ("tests/test_stats.py",),
    ),
    Fault(
        "a dropped cube is called a low timeout",
        "src/simshift/failure_modes.py",
        "if trace.cube_rise[-1] < LIFT_MARGIN:",
        "if trace.cube_rise[-1] >= LIFT_MARGIN:",
        ("tests/test_failure_modes.py",),
    ),
    Fault(
        "a pushed cube is called untouched",
        "src/simshift/failure_modes.py",
        "if not np.any(trace.touched):",
        "if not np.all(trace.touched):",
        ("tests/test_failure_modes.py",),
    ),
    Fault(
        "first success step is off by one",
        "src/simshift/evaluation.py",
        "return Episode(seed, True, step, None)",
        "return Episode(seed, True, step + 1, None)",
        ("tests/test_evaluation.py",),
    ),
    Fault(
        "a job whose checkpoint is gone still counts as done",
        "src/simshift/campaign.py",
        "if artifact is not None and not artifact.exists():",
        "if False:",
        ("tests/test_campaign.py",),
    ),
    Fault(
        "a job key ignores the keys of the jobs it needs",
        "src/simshift/campaign.py",
        "json.dumps([kind, params, sorted(dep_keys)], sort_keys=True, default=str)",
        "json.dumps([kind, params, []], sort_keys=True, default=str)",
        ("tests/test_campaign.py",),
    ),
    Fault(
        "the domain randomization ranges are not part of the job key",
        "src/simshift/campaign.py",
        'if mode == "dr":',
        'if mode == "none":',
        ("tests/test_campaign.py",),
    ),
    Fault(
        "fewer workers shrink the PPO batch",
        "src/simshift/campaign.py",
        "batch = self.ppo.num_envs * self.ppo.rollout_steps",
        "batch = self.ppo.rollout_steps",
        ("tests/test_campaign.py",),
    ),
    Fault(
        "the evaluation skips the first cell",
        "src/simshift/campaign.py",
        '"cells": sorted(cells),',
        '"cells": sorted(cells)[1:],',
        ("tests/test_campaign.py",),
    ),
    Fault(
        "the time estimate ignores the worker cap",
        "src/simshift/campaign.py",
        "ppo_speed = speeds.ppo_steps_per_second * ppo_workers / settings.ppo.num_envs",
        "ppo_speed = speeds.ppo_steps_per_second",
        ("tests/test_campaign.py",),
    ),
    Fault(
        "nominal PPO is trained with domain randomization and the reverse",
        "src/simshift/campaign.py",
        'randomization = settings.randomization if params["mode"] == "dr" else None',
        'randomization = settings.randomization if params["mode"] != "dr" else None',
        ("tests/test_campaign.py",),
    ),
    Fault(
        "PPO training environments all share one cube size seed",
        "src/simshift/campaign.py",
        'env_config = LiftConfig(variant=settings.variant, env_seed=params["seed"] * 100)',
        'env_config = LiftConfig(variant=settings.variant, env_seed=params["seed"] * 1)',
        ("tests/test_campaign.py",),
    ),
    Fault(
        "a failed PPO run leaves its simulator processes running",
        "src/simshift/campaign.py",
        "    finally:\n        vec.close()\n    policy.save(paths.checkpoint(job.id))",
        "    finally:\n        pass\n    policy.save(paths.checkpoint(job.id))",
        ("tests/test_campaign.py",),
    ),
    Fault(
        "one family with a gain is enough for the domain randomization claim",
        "src/simshift/report.py",
        'result["dr_claim_holds"] = len(wins) >= 2',
        'result["dr_claim_holds"] = len(wins) >= 1',
        ("tests/test_report.py",),
    ),
    Fault(
        "a gain counts when only the upper end of the interval is above zero",
        "src/simshift/report.py",
        'difference(data, "ppo-dr", "ppo-nominal", name).low > 0',
        'difference(data, "ppo-dr", "ppo-nominal", name).high > 0',
        ("tests/test_report.py",),
    ),
    Fault(
        "the domain randomization gain is computed in the other direction",
        "src/simshift/report.py",
        'difference(data, "ppo-dr", "ppo-nominal", name).low > 0',
        'difference(data, "ppo-nominal", "ppo-dr", name).low > 0',
        ("tests/test_report.py",),
    ),
    Fault(
        "the nominal cell counts as a shift family with a gain",
        "src/simshift/report.py",
        'if name != "nominal" and difference',
        "if difference",
        ("tests/test_report.py",),
    ),
    Fault(
        "a family with several significant levels is counted several times",
        "src/simshift/report.py",
        "wins.append(family)\n                    break",
        "wins.append(family)",
        ("tests/test_report.py",),
    ),
    Fault(
        "failures in the nominal cell are added to the shifted ones",
        "src/simshift/report.py",
        'if cell != "nominal":',
        "if True:",
        ("tests/test_report.py",),
    ),
    Fault(
        "the star marks the levels the randomization covers",
        "src/simshift/report.py",
        '"" if randomization.covers(family, level) else "*"',
        '"*" if randomization.covers(family, level) else ""',
        ("tests/test_report.py",),
    ),
    Fault(
        "the stored action is the clipped one, not the sampled one",
        "src/simshift/ppo.py",
        "buf_obs[t], buf_act[t] = z.numpy(), action.numpy()",
        "buf_obs[t], buf_act[t] = z.numpy(), "
        "np.clip(action.numpy(), vec_env.action_low, vec_env.action_high)",
        ("tests/test_ppo.py",),
    ),
    Fault(
        "advantages are not normalized",
        "src/simshift/ppo.py",
        'flat["adv"] = (flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-8)',
        'flat["adv"] = flat["adv"]',
        ("tests/test_ppo.py",),
    ),
    Fault(
        "the time-limit bootstrap reads the observation after the reset",
        "src/simshift/ppo.py",
        'np.stack([infos[i]["terminal_obs"] for i in np.flatnonzero(done)])',
        "np.stack([next_obs[i] for i in np.flatnonzero(done)])",
        ("tests/test_ppo.py",),
    ),
    Fault(
        "the discounted return does not restart after an episode",
        "src/simshift/ppo.py",
        "discounted[done] = 0.0",
        "discounted[done] += 0.0",
        ("tests/test_ppo.py",),
    ),
    Fault(
        "the learning rate does not decay",
        "src/simshift/ppo.py",
        'group["lr"] = config.learning_rate * (1.0 - update / num_updates)',
        'group["lr"] = config.learning_rate',
        ("tests/test_ppo.py",),
    ),
    Fault(
        "the entropy bonus has the wrong sign",
        "src/simshift/ppo.py",
        "- config.entropy_coef * entropy",
        "+ config.entropy_coef * entropy",
        ("tests/test_ppo.py",),
    ),
    Fault(
        "rewards are divided by the variance of the return, not its std",
        "src/simshift/ppo.py",
        "reward / return_norm.std[0], -10.0, 10.0",
        "reward / return_norm.std[0] ** 2, -10.0, 10.0",
        ("tests/test_ppo.py",),
    ),
)


def run_tests(workdir: Path, tests: tuple[str, ...]) -> tuple[int, list[str]]:
    env = {**os.environ, "PYTHONPATH": str(workdir / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "-rf", *tests]
    done = subprocess.run(command, cwd=workdir, env=env, capture_output=True, text=True)
    failed = re.findall(r"^FAILED (\S+)", done.stdout, flags=re.M)
    return done.returncode, failed


def check_copy_is_imported(workdir: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(workdir / "src")}
    code = "import simshift; print(simshift.__file__)"
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=workdir, env=env, capture_output=True, text=True
    )
    if not done.stdout.strip().startswith(str(workdir)):
        raise SystemExit(f"the copy is not the code under test: {done.stdout.strip()}")


def check_faults() -> None:
    """Every fault must name one expression that exists exactly once, so none is a typo."""
    for fault in FAULTS:
        found = (ROOT / fault.path).read_text().count(fault.old)
        if found != 1:
            raise SystemExit(f"{fault.name}: {found} matches of {fault.old!r} in {fault.path}")
        if fault.old == fault.new:
            raise SystemExit(f"{fault.name}: the fault changes nothing")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="also write the report to this file")
    args = parser.parse_args()
    check_faults()

    lines: list[str] = []

    def say(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    with tempfile.TemporaryDirectory(prefix="simshift-mutants-") as tmp:
        workdir = Path(tmp)
        shutil.copytree(ROOT / "src", workdir / "src")
        shutil.copytree(ROOT / "tests", workdir / "tests")
        shutil.copy(ROOT / "pyproject.toml", workdir / "pyproject.toml")
        check_copy_is_imported(workdir)

        code, _ = run_tests(workdir, ("tests",))
        if code != 0:
            raise SystemExit(f"the tests fail without any fault (exit code {code})")

        survived = 0
        for number, fault in enumerate(FAULTS, 1):
            target = workdir / fault.path
            original = (ROOT / fault.path).read_text()
            target.write_text(original.replace(fault.old, fault.new))
            try:
                code, failed = run_tests(workdir, fault.tests)
            finally:
                target.write_text(original)
            if code == 1:
                say(f"{number:2d} killed    {fault.name}  [{failed[0] if failed else '?'}]")
            else:
                survived += 1
                say(f"{number:2d} SURVIVED  {fault.name}  [pytest exit code {code}]")
        say(f"{len(FAULTS) - survived} of {len(FAULTS)} faults killed")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(lines) + "\n")
    if survived:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
