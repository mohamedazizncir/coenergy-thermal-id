"""Prétraitement des séries et descripteurs physiques (« grey-box »).

Deux usages :

1. :func:`sensor_model` + :func:`make_channels` — transforment ``(T, U)`` bruts en canaux
   d'entrée du réseau (appliqué sur GPU, batch par batch).
2. :func:`physics_features` — descripteurs scalaires interprétables par simulation :
   statistiques de la réponse, énergie injectée, et **identification d'un modèle 1R1C**
   par moindres carrés (``C dT/dt = -H (T - T_ref) + U``) qui fournit une estimation
   « physique » naïve de ``H`` et ``τ = C/H``. Ils servent de baseline (ridge / GBM)
   et d'entrée auxiliaire au modèle hybride.
"""

from __future__ import annotations

import numpy as np
import torch

#: Température initiale commune à toutes les simulations (constatée en EDA).
T0_CELSIUS: float = 4.3
#: Échelle de puissance (W) pour normaliser U.
U_SCALE: float = 1000.0


def sensor_model(T: torch.Tensor, temp_decimals: int | None = 1) -> torch.Tensor:
    """Applique la résolution du capteur de température (0,1 °C dans l'énoncé).

    ``None`` = pleine précision (ablation « capteur idéal »).
    """
    if temp_decimals is None:
        return T
    scale = 10.0**temp_decimals
    return torch.round(T * scale) / scale


def make_channels(T: torch.Tensor, U: torch.Tensor, dt_hours: float) -> torch.Tensor:
    """Construit les 4 canaux d'entrée du réseau à partir de ``T`` et ``U`` ``(B, L)``.

    Canaux (tous d'ordre de grandeur ~1) :

    * ``ΔT = T - T0`` (°C) — la réponse thermique ;
    * ``U / 1 kW`` — la sollicitation ;
    * ``E(t) = ∫U dt`` en kWh / 10 — l'énergie cumulée (bilan d'énergie) ;
    * ``ΔT / (E + ε)`` lissée — une « résistance apparente » (°C/kWh), proxy direct
      de 1/(capacité) aux temps courts et de 1/HLC aux temps longs.

    Returns:
        Tenseur ``(B, 4, L)``.
    """
    dT = T - T0_CELSIUS
    u = U / U_SCALE
    energy = torch.cumsum(u, dim=1) * dt_hours  # kWh
    apparent = dT / (energy + 0.5)  # °C / kWh, ε = 0,5 kWh pour stabiliser le début
    return torch.stack([dT, u, energy / 10.0, apparent], dim=1)


# --------------------------------------------------------------------------------------
# Descripteurs scalaires
# --------------------------------------------------------------------------------------

PHYSICS_FEATURE_NAMES: tuple[str, ...] = (
    "dT_end",  # échauffement final (°C)
    "dT_max",
    "dT_min",
    "dT_mean",
    "slope_last_hour",  # pente finale (°C/h)
    "jump_first_step",  # saut initial (couplage air ↔ parois)
    "energy_kwh",  # énergie totale injectée
    "u_mean_kw",
    "u_std_kw",
    "frac_on",
    "n_switches",
    "dT_end_per_kwh",  # gain apparent (°C/kWh)
    "rc_H",  # 1R1C : H estimé (W/K)
    "rc_C",  # 1R1C : C estimée (kWh/K)
    "rc_tau",  # 1R1C : τ = C/H (h)
    "rc_Tref",  # 1R1C : température de référence estimée
    "rc_rmse",  # qualité de l'ajustement
)


def _rc_fit(T: np.ndarray, U: np.ndarray, dt_hours: float) -> np.ndarray:
    """Ajuste, pour chaque simulation, ``ΔT_{k+1} - ΔT_k = a ΔT_k + b U_k + c``.

    Correspond au modèle 1R1C discrétisé : ``a = -H dt / C``, ``b = dt / C``,
    ``c = H T_ref dt / C``. Résolution vectorisée des équations normales (3×3) pour
    toutes les simulations à la fois. Le premier pas (saut rapide de la maille d'air)
    est exclu.
    """
    x = (T - T0_CELSIUS)[:, 1:-1].astype(np.float64)
    u = (U[:, 1:-1] / 1000.0).astype(np.float64)  # kW
    d = np.diff(T[:, 1:], axis=1).astype(np.float64)
    ones = np.ones_like(x)
    feats = np.stack([x, u, ones], axis=2)  # (N, L', 3)
    A = np.einsum("nki,nkj->nij", feats, feats) + 1e-9 * np.eye(3)
    rhs = np.einsum("nki,nk->ni", feats, d)
    coef = np.linalg.solve(A, rhs[..., None])[..., 0]  # (N, 3)
    a, b, c = coef[:, 0], coef[:, 1], coef[:, 2]
    resid = d - np.einsum("nki,ni->nk", feats, coef)
    rmse = np.sqrt((resid**2).mean(axis=1))
    b_safe = np.where(np.abs(b) < 1e-9, 1e-9, b)
    a_safe = np.where(np.abs(a) < 1e-9, -1e-9, a)
    C_kwh = dt_hours / b_safe  # kWh/K
    H = -a_safe / b_safe * 1000.0  # W/K
    tau = C_kwh * 1000.0 / np.where(np.abs(H) < 1e-6, 1e-6, H)  # h
    Tref = -c / a_safe
    return np.stack([H, C_kwh, tau, Tref, rmse], axis=1)


def physics_features(
    T: np.ndarray,
    U: np.ndarray,
    dt_hours: float,
    temp_decimals: int | None = 1,
    chunk: int = 50_000,
) -> np.ndarray:
    """Calcule :data:`PHYSICS_FEATURE_NAMES` pour chaque simulation.

    Args:
        T: Températures ``(N, L)`` (brutes ; l'arrondi capteur est appliqué ici).
        U: Puissances ``(N, L)`` en W.
        dt_hours: Pas de temps (h).
        temp_decimals: Résolution capteur (``None`` = pleine précision).
        chunk: Taille des blocs traités (mémoire).

    Returns:
        Tableau ``(N, 17)`` en float32. Les valeurs extrêmes du fit 1R1C sont
        écrêtées (quantiles 0,5–99,5 %) pour rester exploitables par un modèle linéaire.
    """
    out = np.empty((T.shape[0], len(PHYSICS_FEATURE_NAMES)), dtype=np.float32)
    steps_hour = int(round(1.0 / dt_hours))
    for s in range(0, T.shape[0], chunk):
        t = np.asarray(T[s : s + chunk], dtype=np.float64)
        if temp_decimals is not None:
            t = np.round(t, temp_decimals)
        u = np.asarray(U[s : s + chunk], dtype=np.float64)
        dT = t - T0_CELSIUS
        energy = u.sum(axis=1) * dt_hours / 1000.0
        on = u > 1.0
        cols = [
            dT[:, -1],
            dT.max(axis=1),
            dT.min(axis=1),
            dT.mean(axis=1),
            (dT[:, -1] - dT[:, -steps_hour - 1]),
            dT[:, 1] - dT[:, 0],
            energy,
            u.mean(axis=1) / 1000.0,
            u.std(axis=1) / 1000.0,
            on.mean(axis=1),
            np.abs(np.diff(on.astype(np.int8), axis=1)).sum(axis=1),
            dT[:, -1] / (energy + 1e-3),
        ]
        rc = _rc_fit(t, u, dt_hours)
        out[s : s + chunk] = np.column_stack(cols + [rc[:, i] for i in range(rc.shape[1])])
    # écrêtage robuste des estimations 1R1C (mal conditionnées sur certains profils)
    for j in range(12, 16):
        lo, hi = np.nanpercentile(out[:, j], [0.5, 99.5])
        out[:, j] = np.clip(np.nan_to_num(out[:, j], nan=np.nanmedian(out[:, j])), lo, hi)
    return out


def excitation_descriptors(U: np.ndarray, dt_hours: float) -> dict[str, np.ndarray]:
    """Descripteurs de la sollicitation calculés à partir de ``U(t)`` seul.

    Ils traduisent les paramètres du générateur (PRBS, puissance…) en grandeurs
    physiques interprétables pour l'étude d'identifiabilité.
    """
    u = np.asarray(U, dtype=np.float64)
    on = u > 1.0
    switches = np.abs(np.diff(on.astype(np.int8), axis=1))
    L = u.shape[1]
    # instant de la dernière coupure (h) : durée de relaxation libre en fin d'essai
    last_on = np.where(on.any(axis=1), L - 1 - np.argmax(on[:, ::-1], axis=1), -1)
    relax_hours = (L - 1 - last_on) * dt_hours
    return {
        "energy_kwh": u.sum(axis=1) * dt_hours / 1000.0,
        "frac_on": on.mean(axis=1),
        "n_switches": switches.sum(axis=1),
        "relax_end_hours": relax_hours,
        "u_std_kw": u.std(axis=1) / 1000.0,
    }
