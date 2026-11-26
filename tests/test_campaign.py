from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from simshift import campaign
from simshift.campaign import (
    Job,
    Paths,
    Settings,
    Speeds,
    Task,
    TaskResult,
    build_policy,
    describe,
    estimated_hours,
    evaluate_cells,
    fit_to_budget,
    is_done,
    load_demos,
    plan,
    policy_ids,
    policy_spec,
    pool_runner,
    run_plan,
    smoke_settings,
    total_seconds,
)
from simshift.envs import LiftConfig
from simshift.expert import ScriptedExpert
from simshift.files import read_json
from simshift.imitation import BCConfig, ChunkPolicy, build_chunks, train_bc
from simshift.obs import RunningNorm
from simshift.ppo import ActorCritic, PPOPolicy
from simshift.shifts import NOMINAL, Randomization, Shift, grid_cells


def by_kind(jobs: list[Job]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for job in jobs:
        counts[job.kind] = counts.get(job.kind, 0) + 1
    return counts


def test_default_plan_has_the_jobs_the_study_needs() -> None:
    jobs = plan(Settings())
    assert by_kind(jobs) == {"demos": 3, "bc": 12, "ppo": 6, "eval": 19, "ablate": 6}
    assert len({j.id for j in jobs}) == len(jobs) == len({j.key for j in jobs})
    assert "eval-expert" in {j.id for j in jobs} and len(policy_ids(Settings())) == 18


def test_every_job_comes_after_the_jobs_it_needs() -> None:
    seen: set[str] = set()
    for job in plan(Settings()):
        assert set(job.deps) <= seen
        seen.add(job.id)


def test_the_default_campaign_fits_in_the_time_budget() -> None:
    assert estimated_hours(Settings()) < 8
    assert fit_to_budget(Settings(), 8.0) == (Settings(), [])


def test_evaluation_covers_every_cell_with_paired_episodes() -> None:
    job = next(j for j in plan(Settings()) if j.id == "eval-ppo-dr-s1")
    assert len(job.params["cells"]) == len(grid_cells()) == 21 and job.params["episodes"] == 50
    assert job.params["shifts"]["delay_3"]["action_delay"] == 3
    ablation = next(j for j in plan(Settings()) if j.id == "ablate-bc-flow-n50-s2")
    assert ablation.params["k_values"] == [1, 2, 4, 8, 16] and ablation.deps == ("bc-flow-n50-s2",)


def test_keys_follow_the_settings_that_matter() -> None:
    base = {j.id: j.key for j in plan(Settings())}
    more_episodes = {j.id: j.key for j in plan(replace(Settings(), eval_episodes=60))}
    assert base["ppo-nominal-s1"] == more_episodes["ppo-nominal-s1"]
    assert base["eval-ppo-nominal-s1"] != more_episodes["eval-ppo-nominal-s1"]
    longer = {j.id: j.key for j in plan(replace(Settings(), bc_steps=9000))}
    assert base["bc-mse-n50-s1"] != longer["bc-mse-n50-s1"]
    assert base["eval-bc-mse-n50-s1"] != longer["eval-bc-mse-n50-s1"]
    assert base["demos-s1"] == longer["demos-s1"]


def test_the_worker_cap_changes_neither_the_keys_nor_the_batch_size() -> None:
    wide, narrow = Settings(max_workers=6), Settings(max_workers=3)
    assert [j.key for j in plan(wide)] == [j.key for j in plan(narrow)]
    config = narrow.ppo_config()
    assert config.num_envs == 3 and config.num_envs * config.rollout_steps == 6 * 512
    assert wide.ppo_config().num_envs == 6


def test_fewer_workers_make_the_estimate_longer() -> None:
    few, many = Settings(max_workers=2), Settings(max_workers=6)
    assert total_seconds(plan(few)) > total_seconds(plan(many))


def test_the_worker_cap_stretches_the_ppo_estimate() -> None:
    def seconds(settings: Settings) -> float:
        return next(j for j in plan(settings) if j.id == "ppo-nominal-s1").seconds

    assert seconds(Settings(max_workers=3)) == pytest.approx(2 * seconds(Settings(max_workers=6)))


def test_the_randomization_ranges_are_part_of_the_dr_keys_only() -> None:
    base = {j.id: j.key for j in plan(Settings())}
    wider = Settings(randomization=Randomization(delays=(0, 1, 2, 3)))
    changed = {j.id: j.key for j in plan(wider)}
    for policy in ("ppo-dr-s1", "ppo-dr-s3"):
        assert base[policy] != changed[policy]
        assert base[f"eval-{policy}"] != changed[f"eval-{policy}"]
    for policy in ("ppo-nominal-s1", "bc-mse-n50-s1", "bc-flow-n200-s2"):
        assert base[policy] == changed[policy]
        assert base[f"eval-{policy}"] == changed[f"eval-{policy}"]


def test_smoke_plan_is_small() -> None:
    jobs = plan(smoke_settings())
    assert len(jobs) == 16 and total_seconds(jobs) < 600


def test_the_budget_fit_cuts_episodes_first_then_cells_and_says_so() -> None:
    slow = replace(Settings(), speeds=Speeds(ppo_steps_per_second=70.0))
    assert estimated_hours(slow) > 8
    fitted, notes = fit_to_budget(slow, 8.0)
    assert fitted.eval_episodes == 20 and notes[0] == "cut episodes per cell from 50 to 20"
    cut = [n for n in notes if n.startswith("cut cells")]
    assert cut == ["cut cells from 21 to 11 (nominal and every other level)"]
    assert fitted.cells is not None and fitted.cells[0] == "nominal" and len(fitted.cells) == 11
    assert notes[-1] == "still above the 8 hour budget: nothing more to cut"


def test_a_cut_that_is_enough_stops_there() -> None:
    probe = replace(Settings(), eval_episodes=20)
    budget = estimated_hours(probe) + 0.01
    heavy = replace(Settings(), eval_episodes=50)
    fitted, notes = fit_to_budget(heavy, budget)
    assert estimated_hours(fitted) <= budget and fitted.cells is None
    assert len(notes) == 1 and notes[0].startswith("cut episodes per cell from 50 to ")


def make_artifact(job: Job, paths: Paths) -> None:
    artifact = paths.artifact(job)
    if artifact is not None:
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"x")


def fake_runners(calls: list[str]) -> dict[str, Any]:
    def runner(job: Job, settings: Settings, paths: Paths) -> dict[str, Any]:
        calls.append(job.id)
        make_artifact(job, paths)
        return {"payload": job.id}

    return dict.fromkeys(("ppo", "demos", "bc", "eval", "ablate"), runner)


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    return Paths(tmp_path / "results", tmp_path / "runs")


def quiet(_: str) -> None:
    return None


def test_run_plan_writes_one_record_per_job_and_skips_finished_ones(paths: Paths) -> None:
    settings, jobs = smoke_settings(), plan(smoke_settings())
    calls: list[str] = []
    lines: list[str] = []
    ran = run_plan(jobs, settings, paths, runners=fake_runners(calls), log=lines.append)
    assert ran == [j.id for j in jobs] == calls
    record = read_json(paths.result("demos-s1"))
    assert record["key"] == jobs[0].key and record["payload"] == "demos-s1"
    assert set(record) >= {"job", "kind", "params", "code", "seconds"}
    again = run_plan(jobs, settings, paths, runners=fake_runners(calls), log=lines.append)
    assert again == [] and len(calls) == len(jobs)
    assert sum("skip" in line for line in lines) == len(jobs)


def test_a_job_with_a_stale_key_runs_again(paths: Paths) -> None:
    jobs = plan(smoke_settings())
    run_plan(jobs, smoke_settings(), paths, runners=fake_runners([]), log=quiet)
    changed = plan(replace(smoke_settings(), eval_episodes=3))
    calls: list[str] = []
    run_plan(changed, smoke_settings(), paths, runners=fake_runners(calls), log=quiet)
    assert "ppo-nominal-s1" not in calls and "eval-expert" in calls


def test_a_finished_job_whose_checkpoint_is_gone_runs_again(paths: Paths) -> None:
    jobs = plan(smoke_settings())
    run_plan(jobs, smoke_settings(), paths, runners=fake_runners([]), log=quiet)
    ppo = next(j for j in jobs if j.id == "ppo-dr-s1")
    assert is_done(ppo, paths)
    paths.checkpoint("ppo-dr-s1").unlink()
    assert not is_done(ppo, paths)
    calls: list[str] = []
    run_plan(jobs, smoke_settings(), paths, runners=fake_runners(calls), log=quiet)
    assert calls == ["ppo-dr-s1"]


def test_max_jobs_stops_early_and_a_second_call_finishes(paths: Paths) -> None:
    jobs, calls = plan(smoke_settings()), []
    runners = fake_runners(calls)
    first = run_plan(jobs, smoke_settings(), paths, max_jobs=3, runners=runners, log=quiet)
    assert first == [j.id for j in jobs[:3]]
    second = run_plan(jobs, smoke_settings(), paths, runners=runners, log=quiet)
    assert second == [j.id for j in jobs[3:]]


def test_only_selects_jobs_by_pattern(paths: Paths) -> None:
    calls: list[str] = []
    jobs = plan(smoke_settings())
    run_plan(jobs, smoke_settings(), paths, only="^demos", runners=fake_runners(calls), log=quiet)
    assert calls == ["demos-s1"]


def test_a_job_whose_dependency_is_missing_is_refused(paths: Paths) -> None:
    with pytest.raises(RuntimeError, match="needs demos-s1"):
        run_plan(
            plan(smoke_settings()),
            smoke_settings(),
            paths,
            only="^bc-",
            runners=fake_runners([]),
            log=quiet,
        )


def test_an_interrupted_job_leaves_no_record(paths: Paths) -> None:
    def failing(job: Job, settings: Settings, paths: Paths) -> dict[str, Any]:
        raise KeyboardInterrupt

    jobs = plan(smoke_settings())
    with pytest.raises(KeyboardInterrupt):
        run_plan(jobs, smoke_settings(), paths, runners={"demos": failing}, log=quiet)
    assert not paths.result(jobs[0]).exists() and not is_done(jobs[0], paths)


def test_describe_marks_finished_jobs_and_totals_the_rest(paths: Paths) -> None:
    jobs = plan(smoke_settings())
    run_plan(jobs, smoke_settings(), paths, max_jobs=2, runners=fake_runners([]), log=quiet)
    text = describe(jobs, paths)
    assert text.count("done ") == 2 and text.count("todo ") == len(jobs) - 2
    assert f"{len(jobs) - 2} of {len(jobs)} jobs to run" in text
    assert "estimated wall time" in text and "budget 8 hours" in text


class FakePolicy:
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


def test_ppo_jobs_randomize_the_physics_only_in_the_dr_family(
    monkeypatch: pytest.MonkeyPatch, paths: Paths
) -> None:
    built: list[tuple[int, LiftConfig, Randomization | None]] = []
    seeds: list[int] = []

    class Vec:
        def close(self) -> None:
            return None

    def fake_vec(
        num_envs: int, config: LiftConfig, randomization: Randomization | None = None
    ) -> Vec:
        built.append((num_envs, config, randomization))
        return Vec()

    def fake_train(vec: Vec, config: Any, seed: int, log: Any) -> tuple[FakePolicy, list[Any]]:
        seeds.append(seed)
        return FakePolicy(), [{"steps": 1.0}]

    monkeypatch.setattr(campaign, "lift_vec_env", fake_vec)
    monkeypatch.setattr(campaign, "train_ppo", fake_train)
    settings = Settings(max_workers=3)
    jobs = {job.id: job for job in plan(settings)}
    for job_id in ("ppo-nominal-s2", "ppo-dr-s3"):
        record = campaign.run_ppo(jobs[job_id], settings, paths)
        assert paths.checkpoint(job_id).exists() and record["ppo_effective"]["num_envs"] == 3
    (nominal_workers, nominal_env, nominal_ranges), (dr_workers, dr_env, dr_ranges) = built
    assert nominal_ranges is None and dr_ranges == settings.randomization
    assert (nominal_workers, dr_workers) == (3, 3) and seeds == [2, 3]
    assert (nominal_env.env_seed, dr_env.env_seed) == (200, 300)
    assert (nominal_env.variant, dr_env.variant) == ("b", "b")


def test_a_failed_ppo_run_still_closes_its_simulator_processes(
    monkeypatch: pytest.MonkeyPatch, paths: Paths
) -> None:
    closed: list[bool] = []

    class Vec:
        def close(self) -> None:
            closed.append(True)

    def explode(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("diverged")

    monkeypatch.setattr(campaign, "lift_vec_env", lambda *args, **kwargs: Vec())
    monkeypatch.setattr(campaign, "train_ppo", explode)
    job = next(j for j in plan(Settings()) if j.id == "ppo-dr-s1")
    with pytest.raises(RuntimeError, match="diverged"):
        campaign.run_ppo(job, Settings(), paths)
    assert closed == [True]


def test_evaluate_cells_splits_the_episodes_and_restores_the_seed_order() -> None:
    seeds = list(range(100, 125))
    cells = {"nominal": NOMINAL, "delay_2": Shift(action_delay=2)}
    seen: list[tuple[str, int]] = []

    def run(tasks: Iterable[Task]) -> Iterator[TaskResult]:
        listed = list(tasks)
        seen.extend((t[1], len(t[3])) for t in listed)
        for _, cell, shift, task_seeds in reversed(listed):
            yield cell, task_seeds, [{"seed": s, "delay": shift.action_delay} for s in task_seeds]

    found = evaluate_cells({"kind": "expert"}, cells, seeds, run)
    sizes = [("nominal", 10), ("nominal", 10), ("nominal", 5)]
    assert seen == sizes + [("delay_2", n) for _, n in sizes]
    assert [e["seed"] for e in found["delay_2"]] == seeds
    assert {e["delay"] for e in found["delay_2"]} == {2}
    assert {e["delay"] for e in found["nominal"]} == {0}


def test_load_demos_splits_the_concatenated_arrays(tmp_path: Path) -> None:
    path = tmp_path / "demos.npz"
    np.savez(
        path,
        obs=np.arange(12.0).reshape(6, 2),
        actions=np.arange(18.0).reshape(6, 3),
        lengths=np.array([2, 3, 1]),
        seeds=np.array([5, 6, 7]),
        attempts=np.array(9),
    )
    demos = load_demos(path)
    assert [len(o) for o in demos.observations] == [2, 3, 1] and demos.seeds == [5, 6, 7]
    assert demos.actions[1].shape == (3, 3) and demos.first(2).count == 2 and demos.attempts == 9


def test_policy_specs_point_at_the_checkpoints(paths: Paths) -> None:
    settings = Settings(variant="b")
    assert policy_spec("expert", settings, paths) == {"kind": "expert", "action_dim": 4}
    ppo = policy_spec("ppo-dr-s2", settings, paths)
    assert ppo["kind"] == "ppo" and ppo["path"].endswith("ppo-dr-s2.pt")
    bc = policy_spec("bc-flow-n50-s1", settings, paths, flow_steps=4)
    assert bc["kind"] == "bc" and bc["flow_steps"] == 4
    assert policy_spec("expert", Settings(variant="standard"), paths)["action_dim"] == 7


def test_policies_are_rebuilt_from_their_checkpoints(tmp_path: Path) -> None:
    net = ActorCritic(19, 4, 16, init_log_std=-1.0)
    low, high = -np.ones(4, np.float32), np.ones(4, np.float32)
    PPOPolicy(net, RunningNorm(19), low, high).save(tmp_path / "p.pt")
    assert isinstance(build_policy({"kind": "ppo", "path": str(tmp_path / "p.pt")}), PPOPolicy)

    rng = np.random.default_rng(0)
    data = build_chunks([rng.normal(size=(20, 5))], [rng.uniform(-1, 1, size=(20, 2))], 4)
    config = BCConfig(kind="flow", horizon=4, execute=2, hidden=8, layers=1, train_steps=5)
    model, _ = train_bc(data, config, 0)
    model.save(tmp_path / "b.pt")
    policy = build_policy({"kind": "bc", "path": str(tmp_path / "b.pt"), "flow_steps": 2})
    assert isinstance(policy, ChunkPolicy) and policy.flow_steps == 2
    assert isinstance(build_policy({"kind": "expert", "action_dim": 4}), ScriptedExpert)


def test_main_lists_the_jobs_without_running_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        pytest.fail("--list must not run anything")

    monkeypatch.setattr(campaign, "run_plan", refuse)
    campaign.main(
        ["--smoke", "--list", "--results-dir", str(tmp_path / "r"), "--runs-dir", str(tmp_path)]
    )
    out = capsys.readouterr().out
    assert "ppo-nominal-s1" in out and "16 of 16 jobs to run" in out


def test_main_passes_the_options_to_run_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def record(jobs: list[Job], settings: Settings, paths: Paths, **kwargs: Any) -> None:
        seen.update(kwargs, jobs=len(jobs), workers=settings.max_workers)

    monkeypatch.setattr(campaign, "run_plan", record)
    argv = ["--smoke", "--only", "^eval", "--max-jobs", "4", "--max-workers", "1"]
    campaign.main([*argv, "--results-dir", str(tmp_path), "--runs-dir", str(tmp_path)])
    assert seen == {"only": "^eval", "max_jobs": 4, "jobs": 16, "workers": 1}


@pytest.mark.parametrize("workers", ["0", "7"])
def test_main_refuses_more_than_six_simulator_processes(workers: str) -> None:
    with pytest.raises(SystemExit):
        campaign.main(["--list", "--max-workers", workers])


@pytest.mark.slow
def test_a_pool_gives_the_same_episodes_as_one_process() -> None:
    expert = {"kind": "expert", "action_dim": LiftConfig(variant="b").action_dim}
    cells = {"nominal": NOMINAL, "delay_1": Shift(action_delay=1)}
    seeds = [100_000 + i for i in range(6)]
    single = evaluate_cells(expert, cells, seeds, pool_runner("b", 1))
    pooled = evaluate_cells(expert, cells, seeds, pool_runner("b", 2))
    assert single == pooled


@pytest.mark.slow
def test_a_small_campaign_runs_end_to_end_and_resumes(paths: Paths) -> None:
    settings = replace(smoke_settings(), cells=("nominal", "delay_3"), eval_episodes=2)
    jobs = plan(settings)
    pattern = "^(demos-s1|bc-mse-n2-s1|eval-expert|eval-bc-mse-n2-s1)$"
    ran = run_plan(jobs, settings, paths, only=pattern, log=quiet)
    assert ran == ["demos-s1", "bc-mse-n2-s1", "eval-expert", "eval-bc-mse-n2-s1"]
    record = read_json(paths.result("eval-bc-mse-n2-s1"))
    assert set(record["cells"]) == {"nominal", "delay_3"}
    assert len(record["cells"]["nominal"]["episodes"]) == 2
    assert run_plan(jobs, settings, paths, only=pattern, log=quiet) == []
