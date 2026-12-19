"""Produit toutes les figures et tables de résultats à partir des artefacts d'entraînement.

Usage :
    uv run python scripts/analyze.py

Lit artifacts/runs/ et artifacts/baselines/ ; écrit docs/figures/results_*.png et
artifacts/summary/*.csv. N'a pas besoin des données brutes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from thermid import plots  # noqa: E402
from thermid.evaluate import (  # noqa: E402
    ACTIVE_PARAMS,
    bias_by_true_value,
    bootstrap_ci,
    error_by_param,
    error_map,
    error_table,
    family_metrics,
    influence_summary,
    metrics,
    physics_violations,
)

#: Les entraînements « études » : une seule différence avec study_base.
DURATION = {
    "2 h": "study_duration_2h",
    "4 h": "study_duration_4h",
    "6 h": "study_duration_6h",
    "8 h": "study_base",
}
SENSOR = {"0,1 °C (énoncé)": "study_base", "0,01 °C": "study_sensor_0.01"}
INPUTS = {"T, U": "study_base", "T, U + énergie": "study_energy"}


def _family_r2(runs: Path, mapping: dict[str, str]) -> pd.DataFrame:
    rows = {}
    for label, run in mapping.items():
        f = runs / run / "test_metrics.csv"
        if f.exists():
            rows[label] = family_metrics(pd.read_csv(f, index_col=0))["R2"]
    return pd.DataFrame(rows).T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--art", type=Path, default=Path("artifacts"))
    parser.add_argument("--fig", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    plots.setup_style()
    runs, fig, out = args.art / "runs", args.fig, args.art / "summary"
    out.mkdir(parents=True, exist_ok=True)

    # 1. modèle final
    pred = np.load(runs / "final" / "test_predictions.npz")
    y, yp = pred["y_true"], pred["y_pred"]
    m = metrics(y, yp)
    m.to_csv(out / "final_metrics.csv")
    family_metrics(m).to_csv(out / "final_family_metrics.csv")
    (out / "final_violations.json").write_text(
        json.dumps(physics_violations(yp), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    history = json.loads((runs / "final" / "history.json").read_text(encoding="utf-8"))
    plots.plot_learning_curve(history, fig / "results_learning_curve.png")
    plots.plot_pred_vs_true(y, yp, m, fig / "results_pred_vs_true.png")

    # 2. comparaison avec les baselines
    models = {"Médiane": "median", "Gradient boosting": "boosting"}
    table = {
        k: pd.read_csv(args.art / "baselines" / f"{v}_metrics.csv", index_col=0)
        for k, v in models.items()
        if (args.art / "baselines" / f"{v}_metrics.csv").exists()
    }
    table["V2 : CNN (retenue)"] = m
    table = {
        ("Gradient boosting (8 indices)" if k == "Gradient boosting" else k): v
        for k, v in table.items()
    }
    # la V1 (même découpage, même capteur, même test) : ses baselines et son réseau
    v1_names = {
        "1R1C": "1R1C",
        "Ridge": "Ridge (17 indices)",
        "Gradient boosting": "Gradient boosting (17 indices)",
        "ThermalNet": "V1 : ThermalNet",
    }
    order = [
        "Médiane",
        "1R1C",
        "Ridge (17 indices)",
        "Gradient boosting (8 indices)",
        "Gradient boosting (17 indices)",
        "V1 : ThermalNet",
        "V2 : CNN (retenue)",
    ]
    for metric in ("MAE", "MAPE_%", "R2"):
        comp = pd.DataFrame({k: v[metric] for k, v in table.items()}).T
        v1_file = args.art / "v1" / f"comparison_{metric}.csv"
        if v1_file.exists():
            v1 = pd.read_csv(v1_file, index_col=0).rename(index=v1_names)
            comp = pd.concat([comp, v1.loc[list(v1_names.values())]])
        comp = comp.loc[[k for k in order if k in comp.index]]
        comp.to_csv(out / f"comparison_{metric}.csv")
        if metric == "MAPE_%":
            shown = [
                "Médiane",
                "Gradient boosting (17 indices)",
                "V1 : ThermalNet",
                "V2 : CNN (retenue)",
            ]
            plots.plot_model_comparison(
                comp.loc[[k for k in shown if k in comp.index]].T,
                "MAPE_%",
                fig / "results_comparison.png",
            )

    # 3. influence des réglages de l'essai
    df = error_table(y, yp, pred["sol"], list(pred["sol_names"]))
    tables = {p: error_by_param(df, p) for p in ACTIVE_PARAMS}
    for p, t in tables.items():
        t.to_csv(out / f"error_by_{p}.csv", index=False)
    influence_summary(df).to_csv(out / "influence_summary.csv", index=False)
    plots.plot_error_by_param(tables, fig / "results_settings.png")

    # 3 bis. analyse critique : incertitude des scores, biais selon le bâtiment,
    # réglages combinés (probabilité d'allumage × durée des créneaux)
    bootstrap_ci(y, yp).to_csv(out / "final_bootstrap_ci.csv")
    bias = bias_by_true_value(y, yp)
    bias.to_csv(out / "bias_by_true_value.csv", index=False)
    plots.plot_bias_by_true(bias, fig / "results_bias.png")
    maps = {
        fam: error_map(df, "prbs_probability_on", "prbs_min_duration_hours", fam)
        for fam in ("HLC", "CDT")
    }
    for fam, mp in maps.items():
        mp.to_csv(out / f"error_map_{fam}.csv")
    plots.plot_error_maps(
        maps,
        "durée des créneaux ON/OFF (h)",
        "probabilité d'être allumé",
        fig / "results_map.png",
    )

    # 4. leviers : durée de l'essai, capteur, entrée énergie
    dur, sens, inp = (_family_r2(runs, d) for d in (DURATION, SENSOR, INPUTS))
    dur.to_csv(out / "duration_R2.csv")
    sens.to_csv(out / "sensor_R2.csv")
    inp.to_csv(out / "inputs_R2.csv")
    if len(dur) > 1:
        plots.plot_levers(dur, "Durée de l'essai", fig / "results_duration.png")
    if len(sens) > 1:
        plots.plot_levers(sens, "Résolution du capteur", fig / "results_sensor.png")

    print(m.round(3).to_string())
    print(family_metrics(m).round(3).to_string())
    print(influence_summary(df).round(2).to_string())
    for name, t in (("durée", dur), ("capteur", sens), ("entrées", inp)):
        print(f"--- {name}\n{t.round(3).to_string()}")


if __name__ == "__main__":
    main()
