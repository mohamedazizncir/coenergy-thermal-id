"""Génère les figures et tableaux de résultats (docs/figures/results_*.png, artifacts/summary/).

Ne lit que les artefacts produits par l'entraînement (pas besoin des données brutes).

Usage :
    uv run python scripts/make_result_figures.py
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
from thermid.identifiability import binned_error  # noqa: E402
from thermid.metrics import coverage, family_metrics, physics_violations, regression_metrics  # noqa: E402

BASELINE_NAMES = {
    "constante": "Constante",
    "1r1c": "1R1C",
    "ridge": "Ridge",
    "gradient": "Gradient boosting",
}
ACTIVE = ["max_power_wat", "prbs_min_duration_hours", "prbs_probability_on"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--art", type=Path, default=Path("artifacts"))
    parser.add_argument("--fig", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    plots.setup_style()
    art, fig = args.art, args.fig
    out = art / "summary"
    out.mkdir(parents=True, exist_ok=True)

    # --- modèle final ----------------------------------------------------------------
    run = art / "runs" / "final"
    pred = np.load(run / "test_predictions.npz")
    y, yp, sig = pred["y_true"], pred["y_pred"], pred["sigma"]
    m = regression_metrics(y, yp)
    m.to_csv(out / "final_metrics.csv")
    family_metrics(m).to_csv(out / "final_family_metrics.csv")
    coverage(y, yp, sig).to_csv(out / "final_coverage.csv")
    (out / "final_violations.json").write_text(json.dumps(physics_violations(yp), indent=2))
    plots.plot_pred_vs_true(y, yp, m, fig / "results_pred_vs_true.png")
    plots.plot_calibration(y, yp, sig, fig / "results_calibration.png")
    hist = {"final": json.loads((run / "history.json").read_text())}
    plots.plot_learning_curves(hist, fig / "results_learning_curve.png")

    # --- comparaison avec les baselines ---------------------------------------------
    rows = {}
    for f in sorted((art / "baselines").glob("*_metrics.csv")):
        rows[BASELINE_NAMES.get(f.stem.replace("_metrics", ""), f.stem)] = pd.read_csv(
            f, index_col=0
        )
    rows["ThermalNet"] = m
    order = [k for k in [*BASELINE_NAMES.values(), "ThermalNet"] if k in rows]
    for metric in ["MAE", "MAPE_%", "R2"]:
        t = pd.DataFrame({k: rows[k][metric] for k in order}).T
        t.to_csv(out / f"comparison_{metric}.csv")
    r2 = pd.DataFrame({k: rows[k]["R2"] for k in order if k != "Constante"})
    plots.plot_model_comparison(r2, "R2", fig / "results_comparison.png")

    # --- ablations -------------------------------------------------------------------
    abl = {}
    for d in sorted((art / "runs").glob("abl_*")):
        if (d / "test_metrics.csv").exists():
            abl[d.name] = family_metrics(pd.read_csv(d / "test_metrics.csv", index_col=0))["R2"]
            abl[d.name + "_detail"] = pd.read_csv(d / "test_metrics.csv", index_col=0)["R2"]
    if abl:
        fam = pd.DataFrame({k: v for k, v in abl.items() if not k.endswith("_detail")}).T
        det = pd.DataFrame({k[:-7]: v for k, v in abl.items() if k.endswith("_detail")}).T
        fam.to_csv(out / "ablations_family_R2.csv")
        det.to_csv(out / "ablations_R2.csv")
        dur = {h: f"abl_duration_{h}h" for h in (2, 4, 6)} | {8: "abl_base"}
        dur_df = pd.DataFrame(
            [
                {"durée de l'essai (h)": h, **fam.loc[r].to_dict()}
                for h, r in dur.items()
                if r in fam.index
            ]
        ).sort_values("durée de l'essai (h)")
        if len(dur_df) > 1:
            plots.plot_ablation(
                dur_df,
                "durée de l'essai (h)",
                fig / "results_duration.png",
                "Identifiabilité en fonction de la durée de l'essai",
            )
        sens = {0.1: "abl_base", 0.01: "abl_sensor_0.01", 0.0: "abl_ideal_sensor"}
        sens_df = pd.DataFrame(
            [
                {"résolution capteur (°C)": s, **fam.loc[r].to_dict()}
                for s, r in sens.items()
                if r in fam.index
            ]
        )
        sens_df.to_csv(out / "sensor.csv", index=False)

    # --- identifiabilité -------------------------------------------------------------
    ident = run / "identifiability"
    if ident.exists():
        df = pd.read_csv(ident / "error_table.csv.gz")
        params = [p for p in ACTIVE if p in df.columns]
        curves = {
            (p, f): binned_error(df, p, f, n_bins=10) for p in params for f in ("HLC", "Hb", "CDT")
        }
        plots.plot_binned_errors(curves, params, fig / "results_sensitivity.png")
        desc = [c for c in df.columns if c.startswith("desc_")]
        curves_d = {
            (p, f): binned_error(df, p, f, n_bins=10) for p in desc for f in ("HLC", "Hb", "CDT")
        }
        plots.plot_binned_errors(curves_d, desc, fig / "results_sensitivity_descriptors.png")
        imp = pd.read_csv(ident / "importance.csv", index_col=0)
        share = imp[params].clip(lower=0)
        plots.plot_heatmap(
            share,
            "Part de l'erreur due à chaque paramètre",
            "importance (permutation)",
            fig / "results_importance.png",
            fmt="{:.3f}",
        )
        cells = pd.read_csv(ident / "protocol_cells.csv")
        front = np.load(ident / "pareto_front.npy")
        plots.plot_tradeoff(
            cells,
            front,
            "prbs_min_duration_hours_med",
            fig / "results_tradeoff.png",
            color_label="durée min. des créneaux (h)",
        )
        cells.iloc[front].to_csv(out / "pareto_protocols.csv", index=False)
        best = {f: cells.loc[cells[f"ape_{f}"].idxmin()] for f in ("HLC", "Hb", "CDT")}
        pd.DataFrame(best).T.to_csv(out / "best_protocol_per_family.csv")
    print("figures et tableaux écrits dans", fig, "et", out)
    print(m[["MAE", "MAPE_%", "R2"]].round(3).to_string())


if __name__ == "__main__":
    main()
