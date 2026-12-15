"""Étude d'identifiabilité sur les prédictions de test du modèle final.

Usage :
    uv run python scripts/identifiability.py --run artifacts/runs/final

Sorties dans <run>/identifiability/ : tableaux CSV (sensibilité, importances,
cellules de protocole) réutilisés par le notebook.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from thermid.data import TARGET_NAMES, load_dataset
from thermid.features import excitation_descriptors
from thermid.identifiability import (
    active_parameters,
    error_table,
    param_importance,
    pareto_front,
    protocol_cells,
    sensitivity_summary,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("artifacts/runs/final"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    args = parser.parse_args()
    out = args.run / "identifiability"
    out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.cache)
    pred = np.load(args.run / "test_predictions.npz")
    idx = pred["idx"]
    sol = np.asarray(ds.sol[idx])
    desc = excitation_descriptors(np.asarray(ds.U[idx]), ds.dt_hours)
    df = error_table(pred["y_true"], pred["y_pred"], sol, ds.sol_names, desc)
    params = active_parameters(sol, ds.sol_names)
    print("paramètres actifs :", params)
    df.to_csv(out / "error_table.csv.gz", index=False)

    sens = sensitivity_summary(df, params, list(TARGET_NAMES))
    sens.to_csv(out / "sensitivity.csv", index=False)
    imp = param_importance(df, params, list(TARGET_NAMES))
    imp.to_csv(out / "importance.csv")
    desc_cols = [f"desc_{k}" for k in desc]
    imp_desc = param_importance(df, desc_cols, list(TARGET_NAMES))
    imp_desc.to_csv(out / "importance_descriptors.csv")
    cells = protocol_cells(df, params, q=4)
    cells.to_csv(out / "protocol_cells.csv", index=False)
    front = pareto_front(cells["ape_HLC"].to_numpy(), cells["ape_CDT"].to_numpy())
    np.save(out / "pareto_front.npy", front)
    print(imp.round(3).to_string())
    print(cells.iloc[front].round(2).to_string())


if __name__ == "__main__":
    main()
