"""Étude d'identifiabilité : influence des paramètres de sollicitation sur l'erreur.

Principe : dans le jeu de données, la sollicitation est tirée **indépendamment** du
bâtiment (vérifié en EDA). C'est donc une expérience randomisée : en regroupant les
simulations de test par valeur d'un paramètre, la difficulté propre des bâtiments se
moyenne et la variation d'erreur restante est attribuable au protocole.

Outils :

* :func:`error_table` — erreurs relatives par simulation + paramètres + descripteurs ;
* :func:`binned_error` — courbe erreur = f(paramètre) par quantiles, avec IC bootstrap ;
* :func:`sensitivity_summary` — corrélation de Spearman et ratio pire/meilleur décile ;
* :func:`param_importance` — part d'erreur expliquée par chaque paramètre (GBM +
  importance par permutation), par indicateur ;
* :func:`protocol_cells` + :func:`pareto_front` — compromis HLC ↔ constantes de temps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from thermid.data import TARGET_FAMILY, TARGET_NAMES


def active_parameters(sol: np.ndarray, names: list[str]) -> list[str]:
    """Paramètres de sollicitation réellement libres.

    Écarte les paramètres constants et ceux qui sont une fonction exacte d'un paramètre
    déjà retenu (ex. ``prbs_max_duration = 2 × prbs_min_duration``), qui dilueraient
    l'importance par permutation.
    """
    kept: list[int] = []
    for k in range(len(names)):
        if np.unique(sol[:, k]).size <= 1:
            continue
        if any(abs(spearmanr(sol[:, k], sol[:, j]).statistic) > 0.999 for j in kept):
            continue
        kept.append(k)
    return [names[k] for k in kept]


def error_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sol: np.ndarray,
    sol_names: list[str],
    descriptors: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Une ligne par simulation : APE (%) par indicateur, APE moyen par famille,
    paramètres de sollicitation et descripteurs d'excitation."""
    ape = np.abs(y_pred - y_true) / y_true * 100
    df = pd.DataFrame(ape, columns=[f"ape_{n}" for n in TARGET_NAMES])
    for fam in ("HLC", "Hb", "CDT"):
        cols = [f"ape_{n}" for n in TARGET_NAMES if TARGET_FAMILY[n] == fam]
        df[f"ape_{fam}"] = df[cols].mean(axis=1)
    for k, n in enumerate(sol_names):
        df[n] = sol[:, k]
    for n, v in (descriptors or {}).items():
        df[f"desc_{n}"] = v
    return df


def binned_error(
    df: pd.DataFrame, param: str, target: str, n_bins: int = 10, n_boot: int = 200, seed: int = 0
) -> pd.DataFrame:
    """Erreur moyenne (MAPE) par quantile du paramètre, avec IC 95 % bootstrap."""
    rng = np.random.default_rng(seed)
    x = df[param].to_numpy()
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        e = df[f"ape_{target}"].to_numpy()[b == i]
        if e.size == 0:
            continue
        boots = [rng.choice(e, e.size).mean() for _ in range(n_boot)]
        rows.append(
            {
                "x": float(np.median(x[b == i])),
                "mape": float(e.mean()),
                "lo": float(np.percentile(boots, 2.5)),
                "hi": float(np.percentile(boots, 97.5)),
                "n": int(e.size),
            }
        )
    return pd.DataFrame(rows)


def sensitivity_summary(df: pd.DataFrame, params: list[str], targets: list[str]) -> pd.DataFrame:
    """Pour chaque (paramètre, indicateur) : ρ de Spearman entre paramètre et APE, et
    ratio MAPE(pire décile) / MAPE(meilleur décile) du paramètre."""
    rows = []
    for p in params:
        for t in targets:
            rho = spearmanr(df[p], df[f"ape_{t}"]).statistic
            be = binned_error(df, p, t, n_bins=10, n_boot=1)
            rows.append(
                {
                    "paramètre": p,
                    "indicateur": t,
                    "spearman": rho,
                    "ratio_pire/meilleur": be["mape"].max() / be["mape"].min(),
                    "meilleure_zone": be.loc[be["mape"].idxmin(), "x"],
                }
            )
    return pd.DataFrame(rows)


def param_importance(
    df: pd.DataFrame, params: list[str], targets: list[str], seed: int = 0, max_rows: int = 100_000
) -> pd.DataFrame:
    """Importance de chaque paramètre pour **prédire l'erreur** d'un indicateur.

    Un GBM apprend ``log(APE) = f(paramètres)`` ; l'importance par permutation (chute
    de R²) mesure la part de variance d'erreur imputable à chaque paramètre. Le R² du
    GBM lui-même indique quelle part de l'erreur est *pilotée par le protocole*
    (le reste étant propre au bâtiment ou irréductible).

    Returns:
        DataFrame (indicateurs × paramètres) des importances, + colonne ``R2_protocole``.
    """
    rng = np.random.default_rng(seed)
    sub = df.iloc[rng.permutation(len(df))[:max_rows]]
    half = len(sub) // 2
    X = sub[params].to_numpy()
    out = {}
    for t in targets:
        y = np.log(sub[f"ape_{t}"].to_numpy() + 1e-2)
        gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed)
        gbm.fit(X[:half], y[:half])
        r2 = gbm.score(X[half:], y[half:])
        pi = permutation_importance(gbm, X[half:], y[half:], n_repeats=5, random_state=seed)
        out[t] = dict(zip(params, pi.importances_mean, strict=True)) | {"R2_protocole": r2}
    return pd.DataFrame(out).T


def protocol_cells(
    df: pd.DataFrame, params: list[str], q: int = 4, min_count: int = 200
) -> pd.DataFrame:
    """Découpe l'espace des protocoles en cellules (quantiles de chaque paramètre) et
    calcule l'erreur moyenne par famille dans chaque cellule."""
    keys = []
    for p in params:
        try:
            keys.append(pd.qcut(df[p], q, duplicates="drop"))
        except ValueError:
            keys.append(df[p])
    g = df.groupby(keys, observed=True)
    cols = list(
        dict.fromkeys(["ape_HLC", "ape_Hb", "ape_CDT"] + [f"ape_{n}" for n in TARGET_NAMES])
    )
    agg = g[cols].mean()
    agg["n"] = g.size()
    centers = g[params].median().add_suffix("_med")
    agg = agg.join(centers)
    return agg[agg["n"] >= min_count].reset_index(drop=True)


def pareto_front(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Indices des points non dominés (minimisation de ``a`` et ``b``)."""
    order = np.argsort(a)
    front, best_b = [], np.inf
    for i in order:
        if b[i] < best_b:
            front.append(i)
            best_b = b[i]
    return np.array(front)
