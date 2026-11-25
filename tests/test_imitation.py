from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from simshift.imitation import (
    EMA,
    BCConfig,
    BCModel,
    ChunkPolicy,
    FlowNet,
    build_chunks,
    euler_sample,
    time_embedding,
    train_bc,
)


def small(kind: str, **changes: object) -> BCConfig:
    base = {"kind": kind, "horizon": 4, "execute": 2, "hidden": 64, "layers": 2}
    return BCConfig(**{**base, **changes})


def generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_chunks_stay_inside_their_episode_and_pad_with_the_last_action() -> None:
    first = np.arange(5, dtype=np.float32)[:, None]
    second = np.array([[10.0], [11.0], [12.0]], dtype=np.float32)
    data = build_chunks([first * np.ones((5, 2)), np.zeros((3, 2))], [first, second], horizon=3)
    assert data.chunks.shape == (8, 3, 1) and data.obs.shape == (8, 2)
    assert data.chunks[0, :, 0].tolist() == [0, 1, 2]
    assert data.chunks[3, :, 0].tolist() == [3, 4, 4]
    assert data.chunks[4, :, 0].tolist() == [4, 4, 4]
    assert data.chunks[5, :, 0].tolist() == [10, 11, 12]
    assert data.chunks[7, :, 0].tolist() == [12, 12, 12]


def test_build_chunks_uses_every_step_and_checks_lengths() -> None:
    obs = [np.zeros((6, 3)), np.zeros((4, 3))]
    act = [np.zeros((6, 2)), np.zeros((4, 2))]
    assert build_chunks(obs, act, horizon=8).obs.shape[0] == 10
    with pytest.raises(ValueError):
        build_chunks([np.zeros((3, 3))], [np.zeros((4, 2))], horizon=2)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        BCConfig(kind="diffusion")
    with pytest.raises(ValueError):
        BCConfig(horizon=4, execute=5)
    with pytest.raises(ValueError):
        BCConfig(execute=0)


def test_standardizing_lets_the_network_see_differences_of_a_thousandth() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=400).astype(np.float32)
    obs = np.stack([1.0 + 1e-3 * x, np.full(400, 2.0)], axis=1).astype(np.float32)
    action = (0.8 * np.tanh(2 * x))[:, None].astype(np.float32)
    data = build_chunks([obs], [action], horizon=1)

    def rmse(normalize: bool) -> float:
        config = small("mse", horizon=1, execute=1, train_steps=600, normalize=normalize)
        model, _ = train_bc(data, config, seed=0)
        predicted = np.array([model.predict(o, generator())[0, 0] for o in obs])
        return float(np.sqrt(np.mean((predicted - action[:, 0]) ** 2)))

    assert rmse(normalize=False) > 1.5 * rmse(normalize=True)


def test_without_normalization_the_statistics_stay_at_their_identity() -> None:
    obs = np.random.default_rng(0).normal(5.0, 2.0, size=(30, 3)).astype(np.float32)
    data = build_chunks([obs], [np.zeros((30, 2), dtype=np.float32)], horizon=2)
    raw, _ = train_bc(data, small("mse", horizon=2, normalize=False, train_steps=3), seed=0)
    assert raw.obs_norm.count == 0 and raw.act_norm.count == 0
    standardized, _ = train_bc(data, small("mse", horizon=2, train_steps=3), seed=0)
    assert standardized.obs_norm.count == 30 and standardized.act_norm.count == 60


def test_time_embedding_shape_and_first_row() -> None:
    emb = time_embedding(torch.tensor([[0.0], [0.5]]), dim=32)
    assert emb.shape == (2, 32)
    assert emb[0, :16].abs().max() == 0 and torch.allclose(emb[0, 16:], torch.ones(16))
    assert emb.abs().max() <= 1.0


@pytest.mark.parametrize("steps", [1, 2, 5, 16])
def test_euler_is_exact_for_the_straight_path_velocity(steps: int) -> None:
    target = torch.tensor([[0.7, -0.3]])
    times: list[float] = []

    def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        times.append(float(t[0, 0]))
        return (target - x) / (1.0 - t)

    out = euler_sample(velocity, torch.randn(1, 2, generator=generator(1)), steps)
    torch.testing.assert_close(out, target)
    assert times == pytest.approx([k / steps for k in range(steps)])


def test_euler_rejects_zero_steps() -> None:
    with pytest.raises(ValueError):
        euler_sample(lambda x, t: x, torch.zeros(1, 1), 0)


def test_ema_warms_up_then_follows_the_weights() -> None:
    net = torch.nn.Linear(1, 1, bias=False)
    net.weight.data.fill_(1.0)
    ema = EMA(net, decay=0.9)
    net.weight.data.fill_(2.0)
    ema.update(net)
    warm = min(0.9, 2 / 11)
    assert float(ema.shadow.weight) == pytest.approx(1.0 + (1 - warm) * 1.0)
    for _ in range(200):
        ema.update(net)
    assert float(ema.shadow.weight) == pytest.approx(2.0, abs=1e-3)
    assert not ema.shadow.weight.requires_grad


def overfit_data() -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(16, 6)).astype(np.float32)
    actions = rng.uniform(-0.8, 0.8, size=(16, 3)).astype(np.float32)
    return obs, [obs], [actions]


def test_mse_fits_sixteen_samples() -> None:
    obs, observations, actions = overfit_data()
    data = build_chunks(observations, actions, horizon=1)
    config = small("mse", horizon=1, execute=1, train_steps=1500, batch_size=16)
    model, history = train_bc(data, config, seed=0)
    assert history[-1]["loss"] < 0.01
    error = [abs(model.predict(obs[i], generator())[0] - actions[0][i]).max() for i in range(16)]
    assert max(error) < 0.15


def test_flow_conditions_on_the_observation() -> None:
    obs = np.stack([np.zeros(2), np.ones(2)]).astype(np.float32)
    actions = np.array([[0.8], [-0.8]], dtype=np.float32)
    data = build_chunks([obs], [actions], horizon=1)
    config = small("flow", horizon=1, execute=1, train_steps=1500, batch_size=32, flow_steps=8)
    model, _ = train_bc(data, config, seed=1)
    low = model.predict(obs[0], generator(3))[0, 0]
    high = model.predict(obs[1], generator(3))[0, 0]
    assert low == pytest.approx(0.8, abs=0.2) and high == pytest.approx(-0.8, abs=0.2)


def bimodal_data(n: int = 400) -> object:
    rng = np.random.default_rng(5)
    signs = rng.choice([-1.0, 1.0], size=n).astype(np.float32)
    return build_chunks([np.zeros((n, 2), dtype=np.float32)], [signs[:, None]], horizon=1)


def test_mse_averages_the_two_modes() -> None:
    model, _ = train_bc(bimodal_data(), small("mse", horizon=1, execute=1, train_steps=1200), 2)
    assert abs(model.predict(np.zeros(2, np.float32), generator())[0, 0]) < 0.25


def test_flow_keeps_both_modes_and_one_euler_step_collapses_to_their_mean() -> None:
    config = small("flow", horizon=1, execute=1, train_steps=2500, flow_steps=8)
    model, _ = train_bc(bimodal_data(), config, seed=3)
    zero = np.zeros(2, dtype=np.float32)
    many = np.array([model.predict(zero, generator(s))[0, 0] for s in range(200)])
    assert (many < -0.5).mean() > 0.25 and (many > 0.5).mean() > 0.25
    one = np.array([model.predict(zero, generator(s), flow_steps=1)[0, 0] for s in range(200)])
    assert np.median(np.abs(one)) < 0.25 and np.abs(many).mean() > 0.7


def test_flow_sampling_replays_with_the_generator() -> None:
    model, _ = train_bc(bimodal_data(60), small("flow", horizon=1, execute=1, train_steps=50), 0)
    zero = np.zeros(2, dtype=np.float32)
    first = model.predict(zero, generator(4))
    np.testing.assert_array_equal(first, model.predict(zero, generator(4)))
    assert not np.array_equal(first, model.predict(zero, generator(5)))


def test_training_replays_with_the_seed() -> None:
    data = build_chunks(*overfit_data()[1:], horizon=2)
    config = small("flow", horizon=2, train_steps=60)
    first, _ = train_bc(data, config, seed=7)
    second, _ = train_bc(data, config, seed=7)
    probe = data.obs[0]
    np.testing.assert_array_equal(
        first.predict(probe, generator(1)), second.predict(probe, generator(1))
    )


def test_predictions_are_clipped_to_the_action_range() -> None:
    obs = np.zeros((20, 2), dtype=np.float32)
    data = build_chunks([obs], [np.full((20, 1), 0.99, dtype=np.float32)], horizon=1)
    model, _ = train_bc(data, small("mse", horizon=1, execute=1, train_steps=30), seed=0)
    model.act_norm.mean += 5.0
    assert model.predict(obs[0], generator()).max() == 1.0


class StubModel:
    config = SimpleNamespace(execute=2)

    def __init__(self) -> None:
        self.calls = 0
        self.seeds: list[int] = []

    def predict(self, obs: np.ndarray, gen: torch.Generator, steps: int | None) -> np.ndarray:
        self.calls += 1
        self.seeds.append(int(torch.randint(0, 10_000, (1,), generator=gen)))
        return np.full((4, 1), float(self.calls)) + np.arange(4)[:, None] / 10


def test_chunk_policy_replans_after_the_executed_steps() -> None:
    model = StubModel()
    policy = ChunkPolicy(model)  # type: ignore[arg-type]
    out = [float(policy.act(np.zeros(2))[0]) for _ in range(5)]
    assert out == pytest.approx([1.0, 1.1, 2.0, 2.1, 3.0]) and model.calls == 3


def test_chunk_policy_reset_clears_the_plan_and_seeds_the_sampler() -> None:
    model = StubModel()
    policy = ChunkPolicy(model)  # type: ignore[arg-type]
    policy.reset(11)
    policy.act(np.zeros(2))
    policy.reset(11)
    policy.act(np.zeros(2))
    policy.reset(12)
    policy.act(np.zeros(2))
    assert model.calls == 3 and model.seeds[0] == model.seeds[1] != model.seeds[2]


@pytest.mark.parametrize("kind", ["mse", "flow"])
def test_save_and_load_keep_the_predictions(kind: str, tmp_path: Path) -> None:
    data = build_chunks(*overfit_data()[1:], horizon=2)
    model, _ = train_bc(data, small(kind, horizon=2, train_steps=40), seed=1)
    model.save(tmp_path / "bc.pt")
    loaded = BCModel.load(tmp_path / "bc.pt")
    np.testing.assert_array_equal(
        model.predict(data.obs[2], generator(9)), loaded.predict(data.obs[2], generator(9))
    )
    assert loaded.config == model.config


def test_flow_net_has_the_extra_inputs_of_a_velocity_field() -> None:
    net = FlowNet(5, 8, small("flow", horizon=2))
    out = net(torch.zeros(3, 5), torch.zeros(3, 8), torch.zeros(3, 1))
    assert out.shape == (3, 8)
