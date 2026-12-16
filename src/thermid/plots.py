"""Figures (matplotlib) — style unique pour le notebook et le README.

Code couleur constant dans tout le projet : une couleur par **famille** d'indicateurs
(HLC = bleu, Hb = orange, CDT = vert d'eau), palette validée daltonisme.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thermid.data import TARGET_FAMILY, TARGET_NAMES, TARGET_UNITS

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
FAMILY_COLOR = {"HLC": BLUE, "Hb": ORANGE, "CDT": AQUA}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PRETTY = {
    "HLC": "HLC",
    "HLC_ext": "HLC$_{ext}$",
    "HLC_mit": "HLC$_{mit}$",
    "tau_b": r"$\tau_b$",
    "tau_n": r"$\tau_n$",
    "tau_inf": r"$\tau_\infty$",
    "max_power_wat": "puissance de chauffe (W)",
    "prbs_min_duration_hours": "durée min. des créneaux (h)",
    "prbs_probability_on": "probabilité ON",
    "desc_energy_kwh": "énergie injectée (kWh)",
    "desc_frac_on": "fraction du temps allumé",
    "desc_n_switches": "nombre de commutations",
    "desc_relax_end_hours": "relaxation finale (h)",
    "desc_u_std_kw": "écart-type de U (kW)",
}


def setup_style() -> None:
    """Style sobre : axes et grille en retrait, traits fins."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#bbbbbb",
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
        }
    )


def save(fig: plt.Figure, path: str | Path | None) -> None:
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)


def _color(name: str) -> str:
    return FAMILY_COLOR[TARGET_FAMILY[name]]


# --------------------------------------------------------------------------------------
# EDA
# --------------------------------------------------------------------------------------


def plot_examples(time_h: np.ndarray, T: np.ndarray, U: np.ndarray, titles: list[str], path=None):
    """Quelques simulations : U(t) (aire) et Tint(t) brute + arrondie 0,1 °C."""
    n = len(titles)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 4.6), sharex=True, sharey="row")
    for j in range(n):
        ax = axes[0, j]
        ax.fill_between(time_h, U[j] / 1000, step="post", color=ORANGE, alpha=0.35, lw=0)
        ax.plot(time_h, U[j] / 1000, color=ORANGE, lw=1, drawstyle="steps-post")
        ax.set_title(titles[j], fontsize=9.5)
        ax = axes[1, j]
        ax.plot(time_h, T[j], color=INK2, lw=1, label="brute")
        ax.plot(
            time_h,
            np.round(T[j], 1),
            color=BLUE,
            lw=1.4,
            drawstyle="steps-post",
            label="capteur 0,1 °C",
        )
        ax.set_xlabel("temps (h)")
    axes[0, 0].set_ylabel("U(t) (kW)")
    axes[1, 0].set_ylabel("Tint(t) (°C)")
    axes[1, 0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_target_distributions(y: np.ndarray, path=None):
    fig, axes = plt.subplots(1, 6, figsize=(16, 2.8))
    for k, (ax, name) in enumerate(zip(axes, TARGET_NAMES, strict=True)):
        ax.hist(y[:, k], bins=60, color=_color(name), alpha=0.85, edgecolor="white", linewidth=0.3)
        med = np.median(y[:, k])
        ax.axvline(med, color=INK, lw=1, ls="--")
        ax.set_title(f"{PRETTY[name]}  (méd. {med:.0f} {TARGET_UNITS[name]})", fontsize=10)
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_correlation(matrix: pd.DataFrame, title: str, path=None, annotate: bool = True):
    """Matrice de corrélation (divergente bleu ↔ rouge, milieu neutre)."""
    fig, ax = plt.subplots(figsize=(0.62 * matrix.shape[1] + 2.4, 0.5 * matrix.shape[0] + 1.4))
    im = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(
        range(matrix.shape[1]), [PRETTY.get(c, c) for c in matrix.columns], rotation=45, ha="right"
    )
    ax.set_yticks(range(matrix.shape[0]), [PRETTY.get(c, c) for c in matrix.index])
    ax.grid(False)
    if annotate:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                v = matrix.iat[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(v) > 0.6 else INK,
                )
    fig.colorbar(im, ax=ax, shrink=0.8, label="corrélation")
    ax.set_title(title)
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_hist_grid(
    df: pd.DataFrame, cols: list[str], color: str = ORANGE, path=None, ncols: int = 4
):
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.4 * nrows), squeeze=False)
    for ax, c in zip(axes.flat, cols, strict=False):
        ax.hist(df[c], bins=50, color=color, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.set_title(c, fontsize=9.5)
        ax.set_yticks([])
        ax.grid(False)
    for ax in list(axes.flat)[len(cols) :]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_twins(time_h, T_a, T_b, U, label_a: str, label_b: str, path=None):
    """Deux bâtiments très différents, même sollicitation, réponses quasi identiques."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    ax.plot(time_h, np.round(T_a, 1), color=BLUE, drawstyle="steps-post", label=label_a)
    ax.plot(time_h, np.round(T_b, 1), color=ORANGE, drawstyle="steps-post", ls="--", label=label_b)
    ax.set_xlabel("temps (h)")
    ax.set_ylabel("Tint mesurée (°C, 0,1 °C)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax2 = ax.twinx()
    ax2.fill_between(time_h, U / 1000, step="post", color=INK2, alpha=0.1, lw=0)
    ax2.set_yticks([])
    ax2.grid(False)
    ax2.spines[:].set_visible(False)
    ax = axes[1]
    ax.plot(time_h, T_a - T_b, color=INK, lw=1.2)
    ax.axhspan(-0.05, 0.05, color=BLUE, alpha=0.1, lw=0, label="± ½ résolution capteur")
    ax.set_title("écart brut entre les deux réponses", fontsize=10)
    ax.set_xlabel("temps (h)")
    ax.set_ylabel("ΔT (°C)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, path)
    return fig


# --------------------------------------------------------------------------------------
# Résultats
# --------------------------------------------------------------------------------------


def plot_learning_curves(histories: dict[str, list[dict]], path=None):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
    for c, (name, h) in zip(colors, histories.items(), strict=False):
        ep = [r["epoch"] for r in h]
        ax.plot(ep, [r["train_mse"] for r in h], color=c, ls="--", lw=1.1)
        ax.plot(ep, [r["val_mse"] for r in h], color=c, marker="o", ms=4, label=name)
    ax.set_xlabel("époque")
    ax.set_ylabel("perte (log standardisé)")
    ax.set_title("Courbes d'apprentissage — trait plein : val., pointillé : train")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_pred_vs_true(y_true: np.ndarray, y_pred: np.ndarray, metrics: pd.DataFrame, path=None):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    for k, (ax, name) in enumerate(zip(axes.flat, TARGET_NAMES, strict=True)):
        t, p = y_true[:, k], y_pred[:, k]
        lo, hi = np.percentile(t, [0.5, 99.5])
        ax.hexbin(
            t,
            p,
            gridsize=60,
            extent=(lo, hi, lo, hi),
            cmap="Blues",
            mincnt=1,
            bins="log",
            linewidths=0,
        )
        ax.plot([lo, hi], [lo, hi], color=INK, lw=1, ls="--")
        m = metrics.loc[name]
        ax.set_title(f"{PRETTY[name]} — R² {m['R2']:.2f} · MAPE {m['MAPE_%']:.1f} %", color=INK)
        ax.set_xlabel(f"vrai ({TARGET_UNITS[name]})")
        ax.set_ylabel("prédit")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.grid(False)
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_model_comparison(table: pd.DataFrame, metric: str = "R2", path=None):
    """Barres groupées : indicateurs en x, un modèle par série (ordre fixe)."""
    models = list(table.columns)
    colors = [INK2, "#9c9c9c", YELLOW, ORANGE, BLUE, AQUA, VIOLET, MAGENTA][: len(models)]
    if len(models) <= 3:
        colors = ["#9c9c9c", ORANGE, BLUE][-len(models) :]
    x = np.arange(len(table.index))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, (mname, c) in enumerate(zip(models, colors, strict=False)):
        ax.bar(
            x + (i - (len(models) - 1) / 2) * w, table[mname], width=w * 0.92, color=c, label=mname
        )
    ax.set_xticks(x, [PRETTY.get(i, i) for i in table.index])
    ax.set_ylabel(metric)
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.legend(ncols=min(len(models), 3), fontsize=8.5, loc="upper right")
    ax.set_title(f"{metric} sur le jeu de test, par indicateur et par modèle")
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_binned_errors(curves: dict[tuple[str, str], pd.DataFrame], params: list[str], path=None):
    """Grille paramètres (colonnes) × familles (lignes) : MAPE relatif = f(paramètre).

    Chaque courbe est normalisée par la MAPE globale de la famille (1 = moyenne) afin
    de comparer directement l'effet des paramètres entre familles.
    """
    fams = ["HLC", "Hb", "CDT"]
    fig, axes = plt.subplots(1, len(params), figsize=(3.5 * len(params), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, params, strict=True):
        for f in fams:
            c = curves[(p, f)]
            ref = np.average(c["mape"], weights=c["n"])
            ax.plot(c["x"], c["mape"] / ref, color=FAMILY_COLOR[f], marker="o", ms=4, label=f)
            ax.fill_between(
                c["x"], c["lo"] / ref, c["hi"] / ref, color=FAMILY_COLOR[f], alpha=0.15, lw=0
            )
        ax.axhline(1, color="#bbbbbb", lw=0.8)
        ax.set_xlabel(PRETTY.get(p, p))
    axes[0].set_ylabel("MAPE relative (1 = moyenne)")
    axes[0].legend(fontsize=8.5)
    fig.suptitle(
        "Erreur de chaque famille selon les paramètres de sollicitation (IC 95 %)",
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_heatmap(
    matrix: pd.DataFrame, title: str, cbar_label: str, path=None, fmt: str = "{:.2f}", cmap="Blues"
):
    fig, ax = plt.subplots(figsize=(0.95 * matrix.shape[1] + 2.6, 0.48 * matrix.shape[0] + 1.6))
    im = ax.imshow(matrix.to_numpy(dtype=float), cmap=cmap, aspect="auto")
    ax.set_xticks(
        range(matrix.shape[1]), [PRETTY.get(c, c) for c in matrix.columns], rotation=35, ha="right"
    )
    ax.set_yticks(range(matrix.shape[0]), [PRETTY.get(c, c) for c in matrix.index])
    ax.grid(False)
    vmax = np.nanmax(matrix.to_numpy(dtype=float))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix.iat[i, j]
            ax.text(
                j,
                i,
                fmt.format(v),
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if v > 0.6 * vmax else INK,
            )
    fig.colorbar(im, ax=ax, shrink=0.8, label=cbar_label)
    ax.set_title(title)
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_tradeoff(
    cells: pd.DataFrame, front: np.ndarray, color_by: str, path=None, color_label: str | None = None
):
    """Compromis HLC ↔ CDT entre protocoles (cellules) + front de Pareto."""
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    sc = ax.scatter(
        cells["ape_HLC"],
        cells["ape_CDT"],
        c=cells[color_by],
        cmap="Blues",
        s=28,
        edgecolor="white",
        linewidth=0.6,
    )
    f = cells.iloc[front].sort_values("ape_HLC")
    ax.plot(
        f["ape_HLC"], f["ape_CDT"], color=ORANGE, lw=1.6, marker="o", ms=5, label="front de Pareto"
    )
    fig.colorbar(sc, ax=ax, label=color_label or color_by)
    ax.set_xlabel("MAPE HLC (%)")
    ax.set_ylabel("MAPE moyenne des constantes de temps (%)")
    ax.set_title("Chaque point = un protocole (cellule de paramètres)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_ablation(df: pd.DataFrame, x: str, path=None, title: str = ""):
    """Courbe R² par famille en fonction d'un facteur (durée d'essai, résolution…)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for f in ["HLC", "Hb", "CDT"]:
        ax.plot(df[x], df[f], color=FAMILY_COLOR[f], marker="o", ms=5, label=f)
    # étiquettes en bout de courbe, écartées verticalement pour ne pas se chevaucher
    ends = sorted(((df[f].iloc[-1], f) for f in ["HLC", "Hb", "CDT"]), reverse=True)
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    pos: list[float] = []
    for v, f in ends:
        y = v if not pos else min(v, pos[-1] - 0.06 * span)
        pos.append(y)
        ax.annotate(
            f,
            (df[x].iloc[-1], v),
            xytext=(df[x].iloc[-1] + 0.015 * (df[x].max() - df[x].min()), y),
            textcoords="data",
            color=INK,
            va="center",
            fontsize=9,
            ha="left",
            xycoords="data",
            annotation_clip=False,
        )
    ax.set_xlim(right=df[x].max() + 0.08 * (df[x].max() - df[x].min()))
    ax.set_xlabel(x)
    ax.set_ylabel("R² moyen de la famille (test)")
    ax.set_title(title)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_calibration(y_true, y_pred, sigma_log, path=None):
    """Erreur réelle |log ŷ − log y| vs incertitude prédite σ (par déciles de σ)."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for k, name in enumerate(TARGET_NAMES):
        s = sigma_log[:, k]
        r = np.abs(np.log(y_pred[:, k]) - np.log(y_true[:, k]))
        q = np.quantile(s, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(q, s, side="right") - 1, 0, 9)
        xs = [s[b == i].mean() * 100 for i in range(10)]
        ys = [np.sqrt((r[b == i] ** 2).mean()) * 100 for i in range(10)]
        ls = "-" if name in ("HLC", "HLC_ext", "tau_n") else "--"
        ax.plot(xs, ys, color=_color(name), marker="o", ms=3.5, ls=ls, label=PRETTY[name])
    lim = ax.get_xlim()[1]
    ax.plot([0, lim], [0, lim], color=INK, lw=0.8, ls=":")
    ax.set_xlabel("incertitude prédite σ (%)")
    ax.set_ylabel("erreur observée RMS (%)")
    ax.set_title("Calibration de l'incertitude (par décile de σ)")
    ax.legend(fontsize=8, ncols=2)
    fig.tight_layout()
    save(fig, path)
    return fig
