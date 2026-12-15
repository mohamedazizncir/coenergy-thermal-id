"""Génère les figures d'EDA (docs/figures/eda_*.png) à partir du cache.

Usage :
    uv run python scripts/make_eda_figures.py --cache data/cache
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from thermid import eda, plots  # noqa: E402
from thermid.data import TARGET_NAMES, load_dataset  # noqa: E402

ACTIVE = ["max_power_wat", "prbs_min_duration_hours", "prbs_probability_on"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    parser.add_argument("--n", type=int, default=200_000)
    args = parser.parse_args()
    plots.setup_style()
    full = load_dataset(args.cache)
    ds = eda.sample(full, args.n)
    out = args.out

    # 1. exemples de sollicitations / réponses (du plus lent au plus rapide)
    ex = eda.excitation_frame(ds, ACTIVE)
    picks, titles = [], []
    for label, mask in [
        ("chauffe continue", ex["n_switches"] == 0),
        ("PRBS lent", ex["n_switches"].between(2, 4)),
        ("PRBS rapide", ex["n_switches"] >= 20),
        ("faible rapport cyclique", ex["frac_on"] < 0.5),
    ]:
        i = int(np.flatnonzero(mask.to_numpy())[0])
        picks.append(i)
        titles.append(f"{label}\nP={ds.sol[i, 0] / 1000:.1f} kW, HLC={ds.y[i, 0]:.0f} W/K")
    plots.plot_examples(ds.time_hours, ds.T[picks], ds.U[picks], titles, out / "eda_examples.png")

    # 2. cibles
    plots.plot_target_distributions(ds.y, out / "eda_targets.png")
    corr = pd.DataFrame(np.log(ds.y), columns=list(TARGET_NAMES)).corr()
    plots.plot_correlation(
        corr, "Corrélations entre indicateurs (log)", out / "eda_target_corr.png"
    )

    # 3. sollicitation : paramètres actifs et descripteurs
    plots.plot_hist_grid(
        ex,
        ACTIVE + ["energy_kwh", "frac_on", "n_switches", "relax_end_hours", "u_std_kw"],
        path=out / "eda_solicitation.png",
    )
    indep = eda.independence_check(ds, ACTIVE)
    plots.plot_correlation(
        indep, "Indépendance protocole ↔ bâtiment (Spearman)", out / "eda_independence.png"
    )

    # 4. jumeaux : la limite d'identifiabilité en une image
    i, j, gap = eda.find_twins(full)
    plots.plot_twins(
        full.time_hours,
        np.asarray(full.T[i]),
        np.asarray(full.T[j]),
        np.asarray(full.U[i]),
        f"HLC = {full.y[i, 0]:.0f} W/K, τb = {full.y[i, 3]:.0f} h",
        f"HLC = {full.y[j, 0]:.0f} W/K, τb = {full.y[j, 3]:.0f} h",
        out / "eda_twins.png",
    )
    print(f"jumeaux : {i}, {j} — écart brut max {gap:.3f} °C")
    print(eda.physical_relations(ds).to_string())
    print(eda.quantization_stats(ds).round(3).to_string())


if __name__ == "__main__":
    main()
