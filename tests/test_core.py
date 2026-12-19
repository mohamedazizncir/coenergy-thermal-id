"""Tests unitaires (sans données) : règles physiques, entrées, découpage, métriques."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from thermid.data import split_by_batch
from thermid.evaluate import (
    bias_by_true_value,
    bootstrap_ci,
    error_by_param,
    error_map,
    metrics,
    physics_violations,
)
from thermid.features import FEATURE_NAMES, make_inputs, sensor_model, simple_features
from thermid.model import PhysicsHead, ThermalCNN, log_mse_loss


def _fake_targets(n: int = 256, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    hlc = 100 + 250 * torch.rand(n, generator=g)
    share = 0.2 + 0.6 * torch.rand(n, generator=g)
    tn = 20 + 60 * torch.rand(n, generator=g)
    ti = tn + 5 + 100 * torch.rand(n, generator=g)
    tb = ti + 0.5 + 30 * torch.rand(n, generator=g)
    return torch.stack([hlc, share * hlc, (1 - share) * hlc, tb, tn, ti], dim=1)


def test_physics_rules_hold_for_any_network_output() -> None:
    head = PhysicsHead(8)
    head.set_stats(_fake_targets())
    y = head(torch.randn(1000, 8) * 50)  # sorties extrêmes
    v = physics_violations(y.detach().numpy())
    assert all(rate == 0.0 for rate in v.values()), v


def test_physics_head_can_represent_every_building() -> None:
    """Toute combinaison d'indicateurs valide correspond à des paramètres de la tête."""
    y = _fake_targets()
    p = PhysicsHead.targets_to_params(y)
    hlc = p[:, 0].exp()
    ext = torch.sigmoid(p[:, 1]) * hlc
    tn = p[:, 2].exp()
    ti = tn + p[:, 3].exp()
    tb = ti + p[:, 4].exp()
    assert torch.allclose(torch.stack([hlc, ext, hlc - ext, tb, tn, ti], dim=1), y, rtol=1e-4)


def test_cnn_output_shape_and_sum_rule() -> None:
    model = ThermalCNN(in_channels=2, channels=16, n_blocks=3, hidden=32)
    model.head.set_stats(_fake_targets())
    y = model(torch.randn(5, 2, 240))
    assert y.shape == (5, 6)
    assert torch.allclose(y[:, 0], y[:, 1] + y[:, 2], rtol=1e-5)


def test_sensor_rounds_to_resolution() -> None:
    T = torch.tensor([[4.34, 4.36, 5.049]])
    assert torch.allclose(sensor_model(T, 1), torch.tensor([[4.3, 4.4, 5.0]]))
    assert torch.equal(sensor_model(T, None), T)


def test_inputs_shape_and_energy() -> None:
    T, U = torch.full((2, 240), 5.0), torch.full((2, 240), 4000.0)
    assert make_inputs(T, U, 1 / 30).shape == (2, 2, 240)
    x = make_inputs(T, U, 1 / 30, use_energy=True)
    assert x.shape == (2, 3, 240)
    assert torch.isclose(x[0, 2, -1], torch.tensor(4.0 * 240 / 30))  # 4 kW × 8 h = 32 kWh


def test_simple_features() -> None:
    T = np.full((3, 240), 4.3) + np.linspace(0, 2, 240)
    U = np.full((3, 240), 5000.0)
    F = simple_features(T, U, 1 / 30)
    assert F.shape == (3, len(FEATURE_NAMES))
    assert np.allclose(F[:, FEATURE_NAMES.index("dT_fin")], 2.0, atol=0.06)
    assert np.allclose(F[:, FEATURE_NAMES.index("fraction_allume")], 1.0)


def test_split_is_disjoint_and_complete() -> None:
    batch = np.repeat(np.arange(1, 41), 10)
    s = split_by_batch(batch)
    all_idx = np.concatenate([s.train, s.val, s.test])
    assert len(np.unique(all_idx)) == len(batch)
    assert set(batch[s.test]) == {37, 38, 39, 40}


def test_loss_and_metrics_for_perfect_prediction() -> None:
    y = _fake_targets()
    assert float(log_mse_loss(y, y, torch.log(y).std(dim=0))) < 1e-10
    m = metrics(y.numpy(), y.numpy())
    assert np.allclose(m["R2"], 1.0) and np.allclose(m["MAPE_%"], 0.0)


def test_error_by_param_bins() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"p": rng.random(1000)})
    for fam in ("HLC", "Hb", "CDT"):
        df[f"err_{fam}"] = 10 + 5 * df["p"]  # l'erreur augmente avec le réglage
    t = error_by_param(df, "p", n_bins=5)
    assert len(t) == 5 and t["HLC"].is_monotonic_increasing


def test_bootstrap_and_bias() -> None:
    """Intervalles de confiance ordonnés ; biais nul pour un modèle parfait."""
    rng = np.random.default_rng(0)
    y = rng.uniform(10, 100, size=(2_000, 6))
    noisy = y * rng.uniform(0.9, 1.1, size=y.shape)
    ci = bootstrap_ci(y, noisy, n_boot=50)
    assert (ci["R2_bas"] <= ci["R2_haut"]).all() and (ci["MAPE_bas"] <= ci["MAPE_haut"]).all()
    bias = bias_by_true_value(y, y)
    assert np.allclose(bias["biais_%"], 0) and len(bias) == 6 * 5


def test_error_map_shape() -> None:
    """La carte croisée a une case par combinaison de groupes."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.uniform(size=4_000), "b": rng.uniform(size=4_000), "err_HLC": 1.0})
    m = error_map(df, "a", "b", "HLC", n_bins=4)
    assert m.shape == (4, 4) and np.allclose(m.to_numpy(), 1.0)
