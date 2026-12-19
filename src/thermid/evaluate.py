"""Évaluation : métriques par indicateur et par famille, et influence de l'essai sur l'erreur.

Métriques retenues (3, chacune répond à une question simple) :

* **MAE** — de combien se trompe-t-on, dans l'unité physique (W/K, h) ?
* **MAPE** — de combien en pourcentage (comparable entre indicateurs) ?
* **R²** — quelle part des différences entre bâtiments le modèle explique-t-il ?
  (0 = pas mieux que répondre la moyenne, 1 = parfait)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermid.data import TARGET_FAMILY, TARGET_NAMES

FAMILIES = ("HLC", "Hb", "CDT")
#: Les 3 réglages de l'essai qui varient réellement dans les données (voir EDA).
ACTIVE_PARAMS = ("max_power_wat", "prbs_min_duration_hours", "prbs_probability_on")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """MAE, MAPE (%) et R² pour chacun des 6 indicateurs."""
    rows = {}
    for k, name in enumerate(TARGET_NAMES):
        t, p = y_true[:, k].astype(np.float64), y_pred[:, k].astype(np.float64)
        rows[name] = {
            "famille": TARGET_FAMILY[name],
            "MAE": np.mean(np.abs(p - t)),
            "MAPE_%": np.mean(np.abs(p - t) / t) * 100,
            "R2": 1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2),
        }
    return pd.DataFrame(rows).T.astype({"MAE": float, "MAPE_%": float, "R2": float})


def family_metrics(per_target: pd.DataFrame) -> pd.DataFrame:
    """Moyenne des métriques sans unité (MAPE, R²) par famille."""
    return per_target.groupby("famille", sort=False)[["MAPE_%", "R2"]].mean()


def physics_violations(y_pred: np.ndarray, tol: float = 1e-3) -> dict[str, float]:
    """Pourcentage de prédictions qui violent une règle physique."""
    hlc, ext, mit, tb, tn, ti = (y_pred[:, k] for k in range(6))
    return {
        "HLC = ext + mit": float(np.mean(np.abs(hlc - ext - mit) > tol * hlc) * 100),
        "valeurs > 0": float(np.mean((y_pred <= 0).any(axis=1)) * 100),
        "τn < τ∞ < τb": float(np.mean(~((tn < ti) & (ti < tb))) * 100),
    }


# --------------------------------------------------------------------------------------
# Influence des réglages de l'essai
# --------------------------------------------------------------------------------------


def error_table(
    y_true: np.ndarray, y_pred: np.ndarray, sol: np.ndarray, sol_names: list[str]
) -> pd.DataFrame:
    """Une ligne par simulation de test : erreur relative (%) par indicateur et par
    famille, et les 3 réglages de son essai."""
    ape = np.abs(y_pred - y_true) / y_true * 100
    df = pd.DataFrame(ape, columns=[f"err_{n}" for n in TARGET_NAMES])
    for fam in FAMILIES:
        members = [f"err_{n}" for n in TARGET_NAMES if TARGET_FAMILY[n] == fam]
        df[f"err_{fam}"] = df[members].mean(axis=1)
    for p in ACTIVE_PARAMS:
        df[p] = sol[:, list(sol_names).index(p)]
    return df


def error_by_param(df: pd.DataFrame, param: str, n_bins: int = 5) -> pd.DataFrame:
    """Erreur moyenne de chaque famille par tranche (quantile) d'un réglage.

    Les réglages sont tirés au hasard, indépendamment du bâtiment : chaque tranche
    contient des bâtiments comparables, donc un écart d'erreur entre tranches est dû au
    réglage lui-même. Intervalle de confiance à 95 % : ``± 1,96 · écart-type / √n``.
    """
    bins = pd.qcut(df[param], n_bins, duplicates="drop")
    g = df.groupby(bins, observed=True)
    out = pd.DataFrame({"valeur": g[param].median(), "n": g.size()})
    for fam in FAMILIES:
        col = f"err_{fam}"
        out[fam] = g[col].mean()
        out[f"{fam}_ic"] = 1.96 * g[col].std() / np.sqrt(out["n"])
    return out.reset_index(drop=True)


def influence_summary(df: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Pour chaque réglage et chaque famille : erreur dans la pire et la meilleure tranche,
    et la tranche (valeur médiane) où l'erreur est la plus faible."""
    rows = []
    for p in ACTIVE_PARAMS:
        e = error_by_param(df, p, n_bins)
        for fam in FAMILIES:
            rows.append(
                {
                    "réglage": p,
                    "famille": fam,
                    "erreur_min_%": e[fam].min(),
                    "erreur_max_%": e[fam].max(),
                    "écart_%": (e[fam].max() / e[fam].min() - 1) * 100,
                    "meilleure_valeur": e.loc[e[fam].idxmin(), "valeur"],
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Analyse critique des erreurs
# --------------------------------------------------------------------------------------


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 200, seed: int = 0
) -> pd.DataFrame:
    """Intervalle de confiance à 95 % de la MAPE et du R² (bootstrap sur les simulations).

    On retire ``n_boot`` fois un échantillon de test de même taille, avec remise, et on
    garde les quantiles 2,5 % et 97,5 % de chaque métrique.
    """
    rng = np.random.default_rng(seed)
    t, p = y_true.astype(np.float64), y_pred.astype(np.float64)
    n = len(t)
    mape, r2 = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        tb, pb = t[i], p[i]
        mape.append(np.mean(np.abs(pb - tb) / tb, axis=0) * 100)
        r2.append(1 - ((pb - tb) ** 2).sum(0) / ((tb - tb.mean(0)) ** 2).sum(0))
    mape, r2 = np.array(mape), np.array(r2)
    return pd.DataFrame(
        {
            "MAPE_bas": np.percentile(mape, 2.5, axis=0),
            "MAPE_haut": np.percentile(mape, 97.5, axis=0),
            "R2_bas": np.percentile(r2, 2.5, axis=0),
            "R2_haut": np.percentile(r2, 97.5, axis=0),
        },
        index=list(TARGET_NAMES),
    )


def bias_by_true_value(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 5) -> pd.DataFrame:
    """Erreur relative **signée** (%) selon la vraie valeur de l'indicateur.

    Les simulations sont rangées en ``n_bins`` groupes égaux selon la vraie valeur.
    Un biais positif pour les petites valeurs et négatif pour les grandes montre que le
    modèle ramène les bâtiments extrêmes vers la moyenne.
    """
    rows = []
    for k, name in enumerate(TARGET_NAMES):
        t, p = y_true[:, k], y_pred[:, k]
        q = pd.qcut(t, n_bins, labels=False)
        err = (p - t) / t * 100
        for b in range(n_bins):
            m = q == b
            rows.append(
                {
                    "indicateur": name,
                    "groupe": b + 1,
                    "valeur_vraie_médiane": float(np.median(t[m])),
                    "biais_%": float(err[m].mean()),
                    "MAPE_%": float(np.abs(err[m]).mean()),
                }
            )
    return pd.DataFrame(rows)


def error_map(df: pd.DataFrame, row: str, col: str, family: str, n_bins: int = 4) -> pd.DataFrame:
    """Erreur moyenne d'une famille pour chaque combinaison de deux réglages.

    Chaque réglage est découpé en ``n_bins`` groupes égaux ; la table donne l'erreur
    moyenne (%) dans chaque case, indexée par la valeur médiane des deux réglages.
    """
    r = pd.qcut(df[row], n_bins, duplicates="drop")
    c = pd.qcut(df[col], n_bins, duplicates="drop")
    g = df.groupby([r, c], observed=True)[f"err_{family}"].mean().unstack()
    g.index = df.groupby(r, observed=True)[row].median().round(2).to_numpy()
    g.columns = df.groupby(c, observed=True)[col].median().round(2).to_numpy()
    return g
