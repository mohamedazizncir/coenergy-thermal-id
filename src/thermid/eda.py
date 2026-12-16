"""Analyse exploratoire : fonctions de synthèse réutilisées par le notebook.

Chaque fonction répond à une question précise et renvoie un objet simple
(``DataFrame`` ou ``dict``) que le notebook affiche ou trace.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermid.data import TARGET_NAMES, ThermalDataset
from thermid.features import T0_CELSIUS


def excitation_descriptors(U: np.ndarray, dt_hours: float) -> dict[str, np.ndarray]:
    """Traduit le signal de chauffe U(t) en grandeurs lisibles (énergie, % allumé…)."""
    u = np.asarray(U, dtype=np.float64)
    on = u > 1.0
    L = u.shape[1]
    last_on = np.where(on.any(axis=1), L - 1 - np.argmax(on[:, ::-1], axis=1), -1)
    return {
        "energy_kwh": u.sum(axis=1) * dt_hours / 1000.0,
        "frac_on": on.mean(axis=1),
        "n_switches": np.abs(np.diff(on.astype(np.int8), axis=1)).sum(axis=1),
        "relax_end_hours": (L - 1 - last_on) * dt_hours,
        "u_std_kw": u.std(axis=1) / 1000.0,
    }


def sample(ds: ThermalDataset, n: int, seed: int = 0) -> ThermalDataset:
    """Sous-échantillon aléatoire chargé en RAM (l'EDA n'a pas besoin des 2 M)."""
    rng = np.random.default_rng(seed)
    return ds.subset(rng.choice(len(ds), size=min(n, len(ds)), replace=False))


def data_card(ds: ThermalDataset) -> pd.Series:
    """Fiche d'identité du jeu de données."""
    T = np.asarray(ds.T[:20_000])
    return pd.Series(
        {
            "simulations": f"{len(ds):,}",
            "pas de temps": f"{ds.dt_hours * 60:.0f} min",
            "durée de l'essai": f"{ds.seq_len * ds.dt_hours:.0f} h ({ds.seq_len} pas)",
            "Tint initiale": f"{np.unique(T[:, 0])} °C (identique partout)",
            "valeurs manquantes": int(np.isnan(T).sum()),
            "paramètres de sollicitation": f"{len(ds.sol_names)} (dont actifs : voir tableau)",
        },
        name="valeur",
    )


def solicitation_table(ds: ThermalDataset) -> pd.DataFrame:
    """Pour chaque paramètre du générateur : actif ou constant, plage, quantiles."""
    sol = np.asarray(ds.sol)
    rows = []
    for k, name in enumerate(ds.sol_names):
        v = sol[:, k]
        nun = np.unique(v[:200_000]).size
        rows.append(
            {
                "paramètre": name,
                "statut": "actif" if nun > 1 else "constant",
                "min": v.min(),
                "médiane": np.median(v),
                "max": v.max(),
            }
        )
    return pd.DataFrame(rows).set_index("paramètre")


def independence_check(ds: ThermalDataset, params: list[str]) -> pd.DataFrame:
    """Corrélations (Spearman) paramètres de sollicitation × cibles.

    Des valeurs ≈ 0 signifient que le protocole est tiré indépendamment du bâtiment :
    le jeu de données est une **expérience randomisée**, ce qui rend l'étude
    d'identifiabilité interprétable causalement.
    """
    idx = [ds.sol_names.index(p) for p in params]
    df = pd.DataFrame(np.asarray(ds.sol)[:, idx], columns=params)
    tg = pd.DataFrame(np.asarray(ds.y), columns=list(TARGET_NAMES))
    return pd.concat([df, tg], axis=1).corr(method="spearman").loc[params, list(TARGET_NAMES)]


def excitation_frame(ds: ThermalDataset, params: list[str]) -> pd.DataFrame:
    """Paramètres actifs + descripteurs de U(t) (énergie, commutations, relaxation…)."""
    idx = [ds.sol_names.index(p) for p in params]
    df = pd.DataFrame(np.asarray(ds.sol)[:, idx], columns=params)
    for k, v in excitation_descriptors(np.asarray(ds.U), ds.dt_hours).items():
        df[k] = v
    return df


def physical_relations(ds: ThermalDataset) -> pd.DataFrame:
    """Relations physiques vérifiées sur les cibles (constat → conséquence de modélisation)."""
    y = np.asarray(ds.y, dtype=np.float64)
    hlc, ext, mit, tb, tn, ti = y.T
    cap = tb * hlc / 1000  # kWh/K
    cv = lambda x: np.std(x) / np.mean(x) * 100  # noqa: E731
    rows = [
        (
            "HLC = HLC_ext + HLC_mit",
            f"écart max {np.abs(hlc - ext - mit).max():.1e} W/K",
            "tête de sortie qui impose la somme",
        ),
        (
            "τn < τ∞ < τb",
            f"vrai pour {np.mean((tn < ti) & (ti < tb)) * 100:.1f} % des simulations",
            "incréments positifs dans la tête",
        ),
        ("toutes les cibles > 0", f"min {y.min():.1f}", "sorties exponentielles (log-espace)"),
        (
            "capacité C = τb·HLC",
            f"{np.mean(cap):.1f} kWh/K, CV {cv(cap):.0f} % (vs HLC : {cv(hlc):.0f} %)",
            "τb ≈ C/HLC : HLC et τ sont liés",
        ),
        (
            "τ∞ / τb",
            f"{np.median(ti / tb):.2f} (P5–P95 {np.percentile(ti / tb, 5):.2f}–"
            f"{np.percentile(ti / tb, 95):.2f})",
            "τ∞ quasi proportionnel à τb",
        ),
        ("τn / τ∞", f"{np.median(tn / ti):.2f}", "τn ≈ ⅓ de τ∞"),
        (
            "τ médians vs durée d'essai",
            f"τn {np.median(tn):.0f} h, τb {np.median(tb):.0f} h ≫ 8 h",
            "régime permanent jamais atteint : problème mal posé",
        ),
    ]
    return pd.DataFrame(rows, columns=["relation", "constat", "conséquence"]).set_index("relation")


def quantization_stats(ds: ThermalDataset, decimals: int = 1, n: int = 20_000) -> pd.Series:
    """Combien d'information reste-t-il après l'arrondi capteur à 0,1 °C ?"""
    T = np.asarray(ds.T[:n], dtype=np.float64)
    Tr = np.round(T, decimals)
    levels = np.array([np.unique(r).size for r in Tr])
    rise = T.max(axis=1) - T.min(axis=1)
    return pd.Series(
        {
            "amplitude médiane de la réponse (°C)": np.median(rise),
            "niveaux distincts par courbe (médiane)": np.median(levels),
            "niveaux distincts (P5)": np.percentile(levels, 5),
            "erreur d'arrondi RMS (°C)": np.sqrt(np.mean((Tr - T) ** 2)),
            "part des courbes passant sous T0": np.mean(T.min(axis=1) < T0_CELSIUS - 0.05),
        }
    )


def find_twins(
    ds: ThermalDataset, decimals: int = 1, n_candidates: int = 200_000, seed: int = 0
) -> tuple[int, int, float]:
    """Cherche deux simulations aux HLC très différents dont les **mesures** sont identiques.

    On se restreint aux essais à puissance constante (aucune commutation), où U(t) est
    entièrement défini par la puissance P : à P quasi égale, on compare les courbes
    arrondies et on garde la paire qui maximise l'écart de HLC parmi les paires
    indiscernables par le capteur.

    Returns:
        ``(i, j, écart max brut en °C)`` — indices dans ``ds``.
    """
    rng = np.random.default_rng(seed)
    cand = rng.choice(len(ds), size=min(n_candidates, len(ds)), replace=False)
    U = np.asarray(ds.U[np.sort(cand)])
    cand = np.sort(cand)
    const = np.flatnonzero((U.std(axis=1) < 1e-3) & (U[:, 0] > 0))
    idx = cand[const]
    P = U[const, 0]
    order = np.argsort(P)
    idx, P = idx[order], P[order]
    T = np.round(np.asarray(ds.T[idx], dtype=np.float64), decimals)
    hlc = np.asarray(ds.y[idx, 0])
    best, best_gap = (int(idx[0]), int(idx[1])), -1.0
    for k in range(len(idx)):
        hi = np.searchsorted(P, P[k] * 1.02)  # puissances à ±2 %
        for m in range(k + 1, min(hi, k + 400)):
            if np.array_equal(T[k], T[m]):
                gap = abs(hlc[k] - hlc[m])
                if gap > best_gap:
                    best, best_gap = (int(idx[k]), int(idx[m])), gap
    i, j = best
    raw_gap = float(np.abs(np.asarray(ds.T[i]) - np.asarray(ds.T[j])).max())
    return i, j, raw_gap
