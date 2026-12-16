"""Entrées des modèles : capteur, courbes d'entrée du CNN, indices simples de la baseline."""

from __future__ import annotations

import numpy as np
import torch

#: Température de départ, identique pour toutes les simulations (constaté en EDA).
T0_CELSIUS: float = 4.3


def sensor_model(T: torch.Tensor, temp_decimals: int | None = 1) -> torch.Tensor:
    """Arrondit la température à la résolution du capteur (0,1 °C dans l'énoncé).

    ``None`` = capteur parfait (pas d'arrondi).
    """
    if temp_decimals is None:
        return T
    scale = 10.0**temp_decimals
    return torch.round(T * scale) / scale


def make_inputs(
    T: torch.Tensor, U: torch.Tensor, dt_hours: float, use_energy: bool = False
) -> torch.Tensor:
    """Construit les courbes lues par le CNN, ``(B, C, L)``.

    * ``ΔT = T − 4,3 °C`` : l'échauffement du logement ;
    * ``U`` en kW : le chauffage ;
    * option ``use_energy`` : l'énergie déjà injectée ``E(t) = ∫ U dt`` (kWh).
    """
    u = U / 1000.0
    channels = [T - T0_CELSIUS, u]
    if use_energy:
        channels.append(torch.cumsum(u, dim=1) * dt_hours)
    return torch.stack(channels, dim=1)


#: Indices calculés à la main, utilisés par la baseline classique.
FEATURE_NAMES: tuple[str, ...] = (
    "dT_fin",  # échauffement final (°C)
    "dT_max",
    "dT_moyen",
    "pente_derniere_heure",  # °C/h
    "energie_kwh",  # énergie totale injectée
    "fraction_allume",
    "nb_commutations",
    "dT_fin_par_kwh",  # échauffement par kWh injecté
)


def simple_features(
    T: np.ndarray, U: np.ndarray, dt_hours: float, temp_decimals: int | None = 1
) -> np.ndarray:
    """Calcule :data:`FEATURE_NAMES` pour chaque simulation, ``(N, 8)``."""
    t = np.asarray(T, dtype=np.float64)
    if temp_decimals is not None:
        t = np.round(t, temp_decimals)
    u = np.asarray(U, dtype=np.float64)
    dT = t - T0_CELSIUS
    energy = u.sum(axis=1) * dt_hours / 1000.0
    on = u > 1.0
    one_hour = int(round(1.0 / dt_hours))
    cols = [
        dT[:, -1],
        dT.max(axis=1),
        dT.mean(axis=1),
        dT[:, -1] - dT[:, -one_hour - 1],
        energy,
        on.mean(axis=1),
        np.abs(np.diff(on.astype(np.int8), axis=1)).sum(axis=1),
        dT[:, -1] / (energy + 1e-3),
    ]
    return np.column_stack(cols).astype(np.float32)
