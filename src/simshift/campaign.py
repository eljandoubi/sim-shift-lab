"""The full campaign: an ordered list of resumable jobs, each writing one JSON file."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import re
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from simshift.envs import LiftConfig, LiftEnv
from simshift.evaluation import Policy, eval_seeds, run_episodes
from simshift.expert import (
    Demonstrations,
    ScriptedExpert,
    collect_demonstrations,
    demo_seed_start,
)
from simshift.files import atomic_path, read_json, write_json
from simshift.imitation import BCConfig, BCModel, ChunkPolicy, build_chunks, train_bc
from simshift.pilots import EVAL_ENV_SEED, git_state
from simshift.ppo import PPOConfig, PPOPolicy, train_ppo
from simshift.shifts import NOMINAL, Randomization, Shift, grid_cells
from simshift.vec_env import lift_vec_env

EPISODES_PER_TASK = 10  # evaluation tasks are small, so a pool stays busy until the last one
MEAN_EPISODE_STEPS = 100  # between a 30-step success and a 200-step failure
MIN_EPISODES = 20  # the budget fit never goes below this many episodes per cell
BUDGET_HOURS = 8.0


@dataclass(frozen=True)
class Speeds:
    """Throughput measured by the pilots on a shared 10-core machine, only used for estimates."""

    ppo_steps_per_second: float = 460.0  # 6 workers, pilot b1 under load (850 when quiet)
    env_steps_per_second: float = 220.0  # one process with a policy: demonstrations and evaluation
    pool_efficiency: float = 0.7  # what a shared machine leaves of the ideal speedup
    bc_step_seconds: float = 0.0035  # 8000 steps took 22 to 26 s, flow matching a little longer
    startup_seconds: float = 10.0  # a pool of simulator processes needs this to come up


@dataclass(frozen=True)
class Settings:
    variant: str = "b"
    seeds: tuple[int, ...] = (1, 2, 3)
    ppo: PPOConfig = field(default_factory=lambda: PPOConfig(total_steps=600_000))
    randomization: Randomization = field(default_factory=Randomization)
    demo_count: int = 200
    demo_sizes: tuple[int, ...] = (50, 200)
    bc_steps: int = 8000
    eval_episodes: int = 50
    cells: tuple[str, ...] | None = None  # None: every cell of the grid
    k_values: tuple[int, ...] = (1, 2, 4, 8, 16)
    max_workers: int = 6
    speeds: Speeds = field(default_factory=Speeds)

    def cell_shifts(self) -> dict[str, Shift]:
        every = grid_cells()
        return every if self.cells is None else {name: every[name] for name in self.cells}

    def bc_config(self, kind: str) -> BCConfig:
        return BCConfig(kind=kind, train_steps=self.bc_steps)

    def ppo_config(self) -> PPOConfig:
        """The PPO settings spread over at most `max_workers` processes, same batch size."""
        workers = min(self.ppo.num_envs, self.max_workers)
        batch = self.ppo.num_envs * self.ppo.rollout_steps
        return replace(self.ppo, num_envs=workers, rollout_steps=round(batch / workers))


@dataclass(frozen=True)
class Job:
    id: str
    kind: str
    params: dict[str, Any]
    deps: tuple[str, ...]
    seconds: float
    key: str


@dataclass(frozen=True)
class Paths:
    results: Path
    runs: Path

    def result(self, job: Job | str) -> Path:
        job_id = job if isinstance(job, str) else job.id
        return self.results / f"{job_id}.json"

    def checkpoint(self, policy_id: str) -> Path:
        return self.runs / f"{policy_id}.pt"

    def demos(self, seed: int) -> Path:
        return self.runs / f"demos-s{seed}.npz"

    def artifact(self, job: Job) -> Path | None:
        """The file a job leaves besides its record, if any."""
        if job.kind in ("ppo", "bc"):
            return self.checkpoint(job.id)
        if job.kind == "demos":
            return self.demos(job.params["seed"])
        return None


def _key(kind: str, params: dict[str, Any], dep_keys: Iterable[str]) -> str:
    text = json.dumps([kind, params, sorted(dep_keys)], sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def policy_ids(settings: Settings) -> list[str]:
    ids = [f"ppo-{mode}-s{seed}" for mode in ("nominal", "dr") for seed in settings.seeds]
    for kind in ("mse", "flow"):
        ids += [
            f"bc-{kind}-n{size}-s{seed}" for size in settings.demo_sizes for seed in settings.seeds
        ]
    return ids


def plan(settings: Settings) -> list[Job]:
    """Every job, in an order where each job comes after the jobs it needs."""
    speeds = settings.speeds
    ppo_workers = settings.ppo_config().num_envs
    ppo_speed = speeds.ppo_steps_per_second * ppo_workers / settings.ppo.num_envs
    cells = settings.cell_shifts()
    jobs: list[Job] = []
    keys: dict[str, str] = {}

    def add(
        id_: str, kind: str, params: dict[str, Any], deps: Sequence[str], seconds: float
    ) -> None:
        keys[id_] = _key(kind, params, [keys[d] for d in deps])
        jobs.append(Job(id_, kind, params, tuple(deps), seconds, keys[id_]))

    for seed in settings.seeds:
        params = {"seed": seed, "variant": settings.variant, "count": settings.demo_count}
        demo_steps = settings.demo_count * 1.3 * 45
        add(f"demos-s{seed}", "demos", params, [], demo_steps / speeds.env_steps_per_second)
    for kind in ("mse", "flow"):
        for size in settings.demo_sizes:
            for seed in settings.seeds:
                params = {"kind": kind, "size": size, "seed": seed}
                params["bc"] = settings.bc_config(kind).to_dict()
                seconds = (
                    settings.bc_steps * speeds.bc_step_seconds * (1.1 if kind == "flow" else 1.0)
                )
                add(f"bc-{kind}-n{size}-s{seed}", "bc", params, [f"demos-s{seed}"], seconds)
    for mode in ("nominal", "dr"):
        for seed in settings.seeds:
            params = {"mode": mode, "seed": seed, "variant": settings.variant}
            params["ppo"] = settings.ppo.to_dict()
            if mode == "dr":
                params["randomization"] = asdict(settings.randomization)
            add(f"ppo-{mode}-s{seed}", "ppo", params, [], settings.ppo.total_steps / ppo_speed)

    pool_speed = speeds.env_steps_per_second * settings.max_workers * speeds.pool_efficiency
    episodes = settings.eval_episodes * MEAN_EPISODE_STEPS
    base = {
        "variant": settings.variant,
        "episodes": settings.eval_episodes,
        "cells": sorted(cells),
        "shifts": {name: shift.to_dict() for name, shift in cells.items()},
    }
    for policy in ["expert", *policy_ids(settings)]:
        deps = [] if policy == "expert" else [policy]
        seconds = speeds.startup_seconds + len(cells) * episodes / pool_speed
        add(f"eval-{policy}", "eval", {**base, "policy": policy}, deps, seconds)
    for size in settings.demo_sizes:
        for seed in settings.seeds:
            policy = f"bc-flow-n{size}-s{seed}"
            runs = len(settings.k_values)
            seconds = runs * (speeds.startup_seconds + episodes / pool_speed)
            params = {**base, "policy": policy, "k_values": list(settings.k_values)}
            add(f"ablate-{policy}", "ablate", params, [policy], seconds)
    return jobs


def is_done(job: Job, paths: Paths) -> bool:
    """A job is finished when its record carries today's key and its artifact is still there."""
    path = paths.result(job)
    artifact = paths.artifact(job)
    if artifact is not None and not artifact.exists():
        return False
    return path.exists() and read_json(path).get("key") == job.key


def total_seconds(jobs: Iterable[Job]) -> float:
    return sum(job.seconds for job in jobs)


def estimated_hours(settings: Settings) -> float:
    return total_seconds(plan(settings)) / 3600


def fit_to_budget(settings: Settings, budget_hours: float) -> tuple[Settings, list[str]]:
    """Cut episodes per cell, then cells, until the estimate fits; returns what was cut."""
    current = settings
    while estimated_hours(current) > budget_hours and current.eval_episodes > MIN_EPISODES:
        current = replace(current, eval_episodes=max(MIN_EPISODES, current.eval_episodes - 10))
    notes: list[str] = []
    if current.eval_episodes != settings.eval_episodes:
        notes.append(
            f"cut episodes per cell from {settings.eval_episodes} to {current.eval_episodes}"
        )
    if estimated_hours(current) > budget_hours:
        names = list(current.cell_shifts())
        kept = tuple([names[0], *names[1::2]])
        current = replace(current, cells=kept)
        notes.append(f"cut cells from {len(names)} to {len(kept)} (nominal and every other level)")
    if estimated_hours(current) > budget_hours:
        notes.append(f"still above the {budget_hours:g} hour budget: nothing more to cut")
    return current, notes


def describe(jobs: Sequence[Job], paths: Paths, budget_hours: float = BUDGET_HOURS) -> str:
    lines = []
    for job in jobs:
        state = "done" if is_done(job, paths) else "todo"
        lines.append(f"{state}  {job.id:<26} {job.seconds / 60:7.1f} min")
    pending = [job for job in jobs if not is_done(job, paths)]
    by_kind: dict[str, float] = {}
    for job in pending:
        by_kind[job.kind] = by_kind.get(job.kind, 0.0) + job.seconds
    parts = ", ".join(f"{kind} {seconds / 3600:.2f} h" for kind, seconds in by_kind.items())
    lines.append(f"{len(pending)} of {len(jobs)} jobs to run ({parts})")
    hours = total_seconds(pending) / 3600
    lines.append(f"estimated wall time {hours:.2f} hours; budget {budget_hours:g} hours")
    return "\n".join(lines)


# ---------------------------------------------------------------- policies and evaluation


def policy_spec(
    policy_id: str, settings: Settings, paths: Paths, flow_steps: int | None = None
) -> dict[str, Any]:
    """What a worker needs to rebuild a policy: plain data, so it can cross a process boundary."""
    if policy_id == "expert":
        return {"kind": "expert", "action_dim": LiftConfig(variant=settings.variant).action_dim}
    kind = "ppo" if policy_id.startswith("ppo") else "bc"
    return {"kind": kind, "path": str(paths.checkpoint(policy_id)), "flow_steps": flow_steps}


def build_policy(spec: dict[str, Any]) -> Policy:
    if spec["kind"] == "expert":
        return ScriptedExpert(spec["action_dim"])
    if spec["kind"] == "ppo":
        return PPOPolicy.load(Path(spec["path"]))
    return ChunkPolicy(BCModel.load(Path(spec["path"])), spec.get("flow_steps"))


Task = tuple[dict[str, Any], str, Shift, list[int]]
TaskResult = tuple[str, list[int], list[dict[str, Any]]]
Runner = Callable[[Iterable[Task]], Iterator[TaskResult]]
_worker: dict[str, Any] = {}


def _init_worker(variant: str) -> None:
    torch.set_num_threads(1)
    _worker["env"] = LiftEnv(LiftConfig(variant=variant, env_seed=EVAL_ENV_SEED))
    _worker["policies"] = {}


def _run_task(task: Task) -> TaskResult:
    spec, cell, shift, seeds = task
    cache = _worker["policies"]
    name = json.dumps(spec, sort_keys=True)
    if name not in cache:
        cache[name] = build_policy(spec)
    episodes = run_episodes(_worker["env"], cache[name], shift, seeds)
    return cell, seeds, [e.to_dict() for e in episodes]


def evaluate_cells(
    spec: dict[str, Any], cells: dict[str, Shift], seeds: Sequence[int], run: Runner
) -> dict[str, list[dict[str, Any]]]:
    """Split every cell's episodes into small tasks, run them, put each cell back in seed order."""
    tasks: list[Task] = [
        (spec, name, shift, list(seeds[i : i + EPISODES_PER_TASK]))
        for name, shift in cells.items()
        for i in range(0, len(seeds), EPISODES_PER_TASK)
    ]
    found: dict[str, dict[int, dict[str, Any]]] = {name: {} for name in cells}
    for cell, chunk_seeds, episodes in run(tasks):
        found[cell].update(zip(chunk_seeds, episodes, strict=True))
    return {name: [found[name][s] for s in seeds] for name in cells}


def pool_runner(variant: str, workers: int) -> Runner:
    """Run tasks on `workers` spawned processes, or in this process when there is one."""

    def run(tasks: Iterable[Task]) -> Iterator[TaskResult]:
        if workers == 1:
            _init_worker(variant)
            try:
                yield from map(_run_task, tasks)
            finally:
                _worker["env"].close()
            return
        with mp.get_context("spawn").Pool(workers, _init_worker, (variant,)) as pool:
            yield from pool.imap_unordered(_run_task, tasks)

    return run


# ---------------------------------------------------------------- one runner per job kind


def _progress(name: str, every: int = 20) -> Callable[[dict[str, float]], None]:
    def show(record: dict[str, float]) -> None:
        if record["update"] % every == 0:
            print(
                f"    {name} update {record['update']:.0f} steps {record['steps']:.0f} "
                f"success {record['success_rate']:.2f} return {record['mean_return']:.1f}",
                flush=True,
            )

    return show


def _thin(history: list[dict[str, float]], keep: int = 100) -> list[dict[str, float]]:
    step = max(1, len(history) // keep)
    return history[::step] + ([history[-1]] if history and (len(history) - 1) % step else [])


def run_ppo(job: Job, settings: Settings, paths: Paths) -> dict[str, Any]:
    params = job.params
    config = settings.ppo_config()
    randomization = settings.randomization if params["mode"] == "dr" else None
    env_config = LiftConfig(variant=settings.variant, env_seed=params["seed"] * 100)
    vec = lift_vec_env(config.num_envs, env_config, randomization)
    try:
        policy, history = train_ppo(vec, config, params["seed"], _progress(job.id))
    finally:
        vec.close()
    policy.save(paths.checkpoint(job.id))
    return {"ppo_effective": config.to_dict(), "curve": _thin(history)}


def run_demos(job: Job, settings: Settings, paths: Paths) -> dict[str, Any]:
    seed = job.params["seed"]
    env = LiftEnv(LiftConfig(variant=settings.variant, env_seed=seed * 100))
    try:
        demos = collect_demonstrations(
            env,
            ScriptedExpert(env.action_dim),
            settings.demo_count,
            seed_start=demo_seed_start(seed),
            max_attempts=settings.demo_count * 3,
        )
    finally:
        env.close()
    with atomic_path(paths.demos(seed)) as tmp, tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            obs=np.concatenate(demos.observations),
            actions=np.concatenate(demos.actions),
            lengths=np.array([len(o) for o in demos.observations]),
            seeds=np.array(demos.seeds),
            attempts=np.array(demos.attempts),
        )
    lengths = [len(o) for o in demos.observations]
    return {
        "demonstrations": demos.count,
        "attempts": demos.attempts,
        "expert_success_rate": demos.count / demos.attempts,
        "mean_length": float(np.mean(lengths)),
    }


def load_demos(path: Path) -> Demonstrations:
    with np.load(path) as data:
        cuts = np.cumsum(data["lengths"])[:-1]
        return Demonstrations(
            list(np.split(data["obs"], cuts)),
            list(np.split(data["actions"], cuts)),
            data["seeds"].tolist(),
            int(data["attempts"]),
        )


def run_bc(job: Job, settings: Settings, paths: Paths) -> dict[str, Any]:
    params = job.params
    demos = load_demos(paths.demos(params["seed"])).first(params["size"])
    config = settings.bc_config(params["kind"])
    data = build_chunks(demos.observations, demos.actions, config.horizon)
    model, history = train_bc(data, config, params["seed"])
    model.save(paths.checkpoint(job.id))
    return {"samples": len(data.obs), "loss_curve": _thin(history, 50)}


def _cells_json(cells: dict[str, Shift], found: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {name: {"shift": cells[name].to_dict(), "episodes": found[name]} for name in cells}


def run_eval(job: Job, settings: Settings, paths: Paths) -> dict[str, Any]:
    cells = settings.cell_shifts()
    spec = policy_spec(job.params["policy"], settings, paths)
    run = pool_runner(settings.variant, settings.max_workers)
    found = evaluate_cells(spec, cells, eval_seeds(settings.eval_episodes), run)
    return {"policy": job.params["policy"], "cells": _cells_json(cells, found)}


def run_ablation(job: Job, settings: Settings, paths: Paths) -> dict[str, Any]:
    run = pool_runner(settings.variant, settings.max_workers)
    nominal = {"nominal": NOMINAL}
    by_k = {}
    for k in settings.k_values:
        spec = policy_spec(job.params["policy"], settings, paths, flow_steps=k)
        found = evaluate_cells(spec, nominal, eval_seeds(settings.eval_episodes), run)
        by_k[str(k)] = found["nominal"]
    return {"policy": job.params["policy"], "episodes_by_k": by_k}


JobRunner = Callable[[Job, Settings, Paths], dict[str, Any]]
RUNNERS: dict[str, JobRunner] = {
    "ppo": run_ppo,
    "demos": run_demos,
    "bc": run_bc,
    "eval": run_eval,
    "ablate": run_ablation,
}


def run_plan(
    jobs: Sequence[Job],
    settings: Settings,
    paths: Paths,
    only: str | None = None,
    max_jobs: int | None = None,
    runners: dict[str, JobRunner] | None = None,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Run the jobs that are not finished, one at a time; returns the ids of the jobs it ran."""
    runners = runners or RUNNERS
    by_id = {job.id: job for job in jobs}
    selected = [job for job in jobs if only is None or re.search(only, job.id)]
    ran: list[str] = []
    for index, job in enumerate(selected, 1):
        label = f"[{index}/{len(selected)}]"
        if is_done(job, paths):
            log(f"{label} skip {job.id} (finished)")
            continue
        if max_jobs is not None and len(ran) >= max_jobs:
            log(f"stopping after {max_jobs} jobs; run again to continue")
            break
        missing = [d for d in job.deps if not is_done(by_id[d], paths)]
        if missing:
            raise RuntimeError(f"{job.id} needs {', '.join(missing)} first")
        log(f"{label} run {job.id} (estimated {job.seconds / 60:.1f} min)")
        started = time.perf_counter()
        result = runners[job.kind](job, settings, paths)
        record = {
            "job": job.id,
            "kind": job.kind,
            "key": job.key,
            "params": job.params,
            "code": git_state(),
            "seconds": time.perf_counter() - started,
            **result,
        }
        write_json(paths.result(job), record)
        log(f"{label} done {job.id} in {record['seconds'] / 60:.1f} min")
        ran.append(job.id)
    return ran


# ---------------------------------------------------------------- command line


def smoke_settings() -> Settings:
    """A campaign small enough to run in a couple of minutes, for checking the plumbing."""
    return Settings(
        seeds=(1,),
        ppo=PPOConfig(
            total_steps=2 * 96,
            num_envs=2,
            rollout_steps=96,
            epochs=1,
            minibatch_size=96,
            hidden_dim=32,
        ),
        demo_count=4,
        demo_sizes=(2, 4),
        bc_steps=60,
        eval_episodes=2,
        cells=("nominal", "friction_4", "delay_3"),
        k_values=(1, 4),
        max_workers=2,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full sim-shift campaign, resumable.")
    parser.add_argument("--list", action="store_true", help="print every job and its estimate")
    parser.add_argument("--results-dir", type=Path, default=Path("results/full"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/full"))
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--budget-hours", type=float, default=BUDGET_HOURS)
    parser.add_argument("--only", help="regular expression on job ids")
    parser.add_argument("--max-jobs", type=int, help="stop after this many jobs have run")
    parser.add_argument("--smoke", action="store_true", help="tiny budgets, to check the runner")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not 1 <= args.max_workers <= 6:
        raise SystemExit("--max-workers must be between 1 and 6")
    settings = smoke_settings() if args.smoke else Settings()
    settings = replace(settings, max_workers=min(args.max_workers, settings.max_workers))
    settings, cuts = fit_to_budget(settings, args.budget_hours)
    for note in cuts:
        print(f"budget: {note}")
    paths = Paths(args.results_dir, args.runs_dir)
    jobs = plan(settings)
    if args.list:
        print(describe(jobs, paths, args.budget_hours))
        return
    torch.set_num_threads(2)
    run_plan(jobs, settings, paths, only=args.only, max_jobs=args.max_jobs)
