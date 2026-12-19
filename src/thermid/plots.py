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
    "prbs_min_duration_hours": "durée des créneaux ON/OFF (h)",
    "prbs_probability_on": "probabilité d'être allumé",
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
    """Enregistre la figure si un chemin est donné (sinon elle reste affichée)."""
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)


def _color(name: str) -> str:
    return FAMILY_COLOR[TARGET_FAMILY[name]]


# --------------------------------------------------------------------------------------
# EDA
# --------------------------------------------------------------------------------------


def plot_examples(
    time_h: np.ndarray,
    T: np.ndarray,
    U: np.ndarray,
    titles: list[str],
    path: Path | str | None = None,
) -> plt.Figure:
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


def plot_target_distributions(y: np.ndarray, path: Path | str | None = None) -> plt.Figure:
    """Histogrammes des six indicateurs, colorés par famille."""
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


def plot_twins(
    time_h: np.ndarray,
    T_a: np.ndarray,
    T_b: np.ndarray,
    U: np.ndarray,
    label_a: str,
    label_b: str,
    path: Path | str | None = None,
) -> plt.Figure:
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


def plot_learning_curve(history: list[dict], path: Path | str | None = None) -> plt.Figure:
    """Perte d'entraînement et de validation par époque."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ep = [r["epoch"] for r in history]
    ax.plot(ep, [r["train"] for r in history], color=BLUE, ls="--", lw=1.2, label="train")
    ax.plot(ep, [r["val"] for r in history], color=BLUE, marker="o", ms=4, label="validation")
    ax.set_xlabel("époque")
    ax.set_ylabel("perte (1 = répondre la moyenne)")
    ax.set_title("Courbe d'apprentissage")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_pred_vs_true(
    y_true: np.ndarray, y_pred: np.ndarray, metrics: pd.DataFrame, path: Path | str | None = None
) -> plt.Figure:
    """Nuage prédit / vrai pour chaque indicateur (densité ; diagonale = parfait)."""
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


def plot_model_comparison(
    table: pd.DataFrame, metric: str = "MAPE_%", path: Path | str | None = None
) -> plt.Figure:
    """Barres groupées : un groupe par indicateur, une barre par modèle."""
    models = list(table.columns)
    colors = ["#b5b5b5", ORANGE, VIOLET, BLUE][-len(models) :]
    x = np.arange(len(table.index))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, (name, c) in enumerate(zip(models, colors, strict=False)):
        ax.bar(
            x + (i - (len(models) - 1) / 2) * w, table[name], width=w * 0.92, color=c, label=name
        )
    ax.set_xticks(x, [PRETTY.get(i, i) for i in table.index])
    label = "erreur moyenne (%)" if metric == "MAPE_%" else metric
    ax.set_ylabel(label)
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_ylim(0, float(table.to_numpy().max()) * 1.18)
    ax.legend(ncols=len(models), fontsize=8.5, loc="upper left")
    ax.set_title(
        f"{label.capitalize()} sur les 200 000 simulations de test — plus bas est meilleur"
        if metric == "MAPE_%"
        else f"{label} sur le test"
    )
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_error_by_param(
    tables: dict[str, pd.DataFrame], path: Path | str | None = None
) -> plt.Figure:
    """Erreur de chaque famille selon chaque réglage de l'essai (IC 95 %)."""
    fig, axes = plt.subplots(1, len(tables), figsize=(3.7 * len(tables), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (param, t) in zip(axes, tables.items(), strict=True):
        for fam in ("HLC", "Hb", "CDT"):
            ax.plot(t["valeur"], t[fam], color=FAMILY_COLOR[fam], marker="o", ms=4, label=fam)
            ax.fill_between(
                t["valeur"],
                t[fam] - t[f"{fam}_ic"],
                t[fam] + t[f"{fam}_ic"],
                color=FAMILY_COLOR[fam],
                alpha=0.15,
                lw=0,
            )
        ax.set_xlabel(PRETTY.get(param, param))
    axes[0].set_ylabel("erreur moyenne (%)")
    axes[0].legend(fontsize=8.5)
    fig.suptitle("Erreur selon les réglages de l'essai (plus bas est meilleur)", fontweight="bold")
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_levers(table: pd.DataFrame, title: str, path: Path | str | None = None) -> plt.Figure:
    """Barres groupées : R² de chaque famille pour chaque variante (durée, capteur…)."""
    fams = ["HLC", "Hb", "CDT"]
    x = np.arange(len(table.index))
    w = 0.8 / len(fams)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, fam in enumerate(fams):
        ax.bar(x + (i - 1) * w, table[fam], width=w * 0.92, color=FAMILY_COLOR[fam], label=fam)
    ax.set_xticks(x, list(table.index))
    ax.set_ylabel("R² sur le test")
    ax.set_title(title)
    ax.legend(fontsize=8.5, ncols=3, loc="upper left")
    ax.set_ylim(0, max(0.1, float(table[fams].to_numpy().max()) * 1.25))
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_bias_by_true(table: pd.DataFrame, path: Path | str | None = None) -> plt.Figure:
    """Biais relatif (%) selon la vraie valeur de l'indicateur (5 groupes égaux).

    Les trois constantes de temps se comportent de la même façon : elles sont
    regroupées en une seule courbe (moyenne des trois).
    """
    t = table.copy()
    t["courbe"] = t["indicateur"].where(~t["indicateur"].str.startswith("tau"), "tau")
    g = t.groupby(["courbe", "groupe"], sort=False)["biais_%"].mean().unstack()
    styles = {
        "HLC": ("HLC", BLUE, "-"),
        "HLC_ext": (PRETTY["HLC_ext"], ORANGE, "-"),
        "HLC_mit": (PRETTY["HLC_mit"], ORANGE, "--"),
        "tau": (r"$\tau_b, \tau_n, \tau_\infty$ (moyenne)", AQUA, "-"),
    }
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for key, (label, color, ls) in styles.items():
        ax.plot(g.columns, g.loc[key], marker="o", ms=4, ls=ls, color=color, label=label)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(1, 6), ["très faible", "faible", "moyen", "élevé", "très élevé"])
    ax.set_xlabel("vraie valeur de l'indicateur (5 groupes égaux)")
    ax.set_ylabel("biais moyen (%)")
    ax.set_title("Biais selon la vraie valeur du bâtiment")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, path)
    return fig


def plot_error_maps(
    maps: dict[str, pd.DataFrame], xlabel: str, ylabel: str, path: Path | str | None = None
) -> plt.Figure:
    """Cartes d'erreur (%) pour deux réglages combinés, une carte par famille."""
    fig, axes = plt.subplots(1, len(maps), figsize=(4.3 * len(maps), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (fam, m) in zip(axes, maps.items(), strict=True):
        v = m.to_numpy()
        im = ax.imshow(v, cmap="Blues", aspect="auto", origin="lower")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                dark = v[i, j] > np.nanmin(v) + 0.6 * (np.nanmax(v) - np.nanmin(v))
                ax.text(
                    j,
                    i,
                    f"{v[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if dark else INK,
                )
        ax.set_xticks(range(v.shape[1]), [f"{c:g}" for c in m.columns])
        ax.set_yticks(range(v.shape[0]), [f"{r:g}" for r in m.index])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{fam} : erreur moyenne (%)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    save(fig, path)
    return fig
