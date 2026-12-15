"""Tests unitaires (sans données) : contraintes physiques, fit 1R1C, découpage, métriques."""

from __future__ import annotations

import numpy as np
import torch

from thermid.data import split_by_batch
from thermid.features import (
    PHYSICS_FEATURE_NAMES,
    T0_CELSIUS,
    make_channels,
    physics_features,
    sensor_model,
)
from thermid.identifiability import pareto_front
from thermid.metrics import LogSpaceLoss, family_weights, physics_violations, regression_metrics
from thermid.models import PhysicsHead, ThermalNet


def _fake_targets(n: int = 256, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    hlc = 100 + 250 * torch.rand(n, generator=g)
    share = 0.2 + 0.6 * torch.rand(n, generator=g)
    tn = 20 + 60 * torch.rand(n, generator=g)
    ti = tn + 5 + 100 * torch.rand(n, generator=g)
    tb = ti + 0.5 + 30 * torch.rand(n, generator=g)
    return torch.stack([hlc, share * hlc, (1 - share) * hlc, tb, tn, ti], dim=1)


def test_physics_head_constraints_hold_for_any_input() -> None:
    head = PhysicsHead(8)
    head.set_stats(_fake_targets())
    y = head(torch.randn(1000, 8) * 50)  # entrées extrêmes
    v = physics_violations(y.detach().numpy())
    assert all(rate == 0.0 for rate in v.values()), v


def test_physics_head_parametrisation_is_invertible() -> None:
    y = _fake_targets()
    p = PhysicsHead.targets_to_params(y)
    head = PhysicsHead(1)
    head.loc.zero_()
    head.scale.fill_(1.0)
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.zero_()
    # reconstruction directe à partir des paramètres
    hlc = p[:, 0].exp()
    ext = torch.sigmoid(p[:, 1]) * hlc
    tn = p[:, 2].exp()
    ti = tn + p[:, 3].exp()
    tb = ti + p[:, 4].exp()
    rec = torch.stack([hlc, ext, hlc - ext, tb, tn, ti], dim=1)
    assert torch.allclose(rec, y, rtol=1e-4)


def test_model_forward_shapes_and_constraints() -> None:
    model = ThermalNet(
        in_channels=4,
        n_scalar=len(PHYSICS_FEATURE_NAMES),
        channels=16,
        n_blocks=3,
        gru_hidden=8,
        hidden=32,
    )
    model.head.set_stats(_fake_targets())
    x = torch.randn(5, 4, 240)
    s = torch.randn(5, len(PHYSICS_FEATURE_NAMES))
    y, lv = model(x, s)
    assert y.shape == (5, 6) and lv.shape == (5, 6)
    assert torch.allclose(y[:, 0], y[:, 1] + y[:, 2], rtol=1e-5)


def test_rc_fit_recovers_first_order_building() -> None:
    """Sur un vrai système 1R1C simulé, le fit retrouve H et τ."""
    dt, L, H, C_kwh = 1 / 30, 240, 200.0, 20.0  # W/K, kWh/K → τ = 100 h
    rng = np.random.default_rng(0)
    U = np.repeat(rng.choice([0.0, 6000.0], size=(3, L // 12)), 12, axis=1)
    T = np.full((3, L), T0_CELSIUS)
    for k in range(L - 1):
        T[:, k + 1] = T[:, k] + dt / C_kwh * (U[:, k] / 1000 - H / 1000 * (T[:, k] - T0_CELSIUS))
    F = physics_features(T, U, dt, temp_decimals=None)
    i_h, i_tau = PHYSICS_FEATURE_NAMES.index("rc_H"), PHYSICS_FEATURE_NAMES.index("rc_tau")
    assert np.allclose(F[:, i_h], H, rtol=0.02)
    assert np.allclose(F[:, i_tau], C_kwh * 1000 / H, rtol=0.02)


def test_sensor_model_rounds_to_resolution() -> None:
    T = torch.tensor([[4.34, 4.36, 5.049]])
    assert torch.allclose(sensor_model(T, 1), torch.tensor([[4.3, 4.4, 5.0]]))
    assert torch.equal(sensor_model(T, None), T)


def test_channels_shape() -> None:
    x = make_channels(torch.full((2, 240), 5.0), torch.full((2, 240), 4000.0), 1 / 30)
    assert x.shape == (2, 4, 240)


def test_split_is_disjoint_and_complete() -> None:
    batch = np.repeat(np.arange(1, 41), 10)
    s = split_by_batch(batch)
    all_idx = np.concatenate([s.train, s.val, s.test])
    assert len(np.unique(all_idx)) == len(batch)
    assert set(batch[s.test]) == {37, 38, 39, 40}


def test_loss_is_zero_for_perfect_prediction_and_weights_sum_to_one() -> None:
    y = _fake_targets()
    loss_fn = LogSpaceLoss(torch.log(y).std(dim=0), nll_weight=0.0)
    total, mse = loss_fn(y, torch.zeros_like(y), y)
    assert float(mse) < 1e-10
    assert abs(float(family_weights().sum()) - 1) < 1e-6


def test_regression_metrics_perfect() -> None:
    y = _fake_targets().numpy()
    m = regression_metrics(y, y)
    assert np.allclose(m["R2"], 1.0) and np.allclose(m["MAPE_%"], 0.0)


def test_pareto_front() -> None:
    a = np.array([1.0, 2.0, 3.0, 1.5])
    b = np.array([3.0, 1.0, 0.5, 4.0])
    assert set(pareto_front(a, b)) == {0, 1, 2}
