"""Étude d'identifiabilité sur les prédictions de test du modèle final.

Usage :
    uv run python scripts/identifiability.py --run artifacts/runs/final

Sorties dans <run>/identifiability/ : tableaux CSV (sensibilité, importances,
cellules de protocole) réutilisés par le notebook.

Si ``error_table.csv.gz`` existe déjà, l'étude est recalculée à partir de ce tableau,
sans avoir besoin des données brutes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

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

    table = out / "error_table.csv.gz"
    if table.exists():
        df = pd.read_csv(table)
        sol_names = [c for c in df.columns if not c.startswith(("ape_", "desc_"))]
        params = active_parameters(df[sol_names].to_numpy(), sol_names)
        desc_cols = [c for c in df.columns if c.startswith("desc_")]
    else:
        ds = load_dataset(args.cache)
        pred = np.load(args.run / "test_predictions.npz")
        idx = pred["idx"]
        sol = np.asarray(ds.sol[idx])
        desc = excitation_descriptors(np.asarray(ds.U[idx]), ds.dt_hours)
        df = error_table(pred["y_true"], pred["y_pred"], sol, ds.sol_names, desc)
        params = active_parameters(sol, ds.sol_names)
        desc_cols = [f"desc_{k}" for k in desc]
        df.to_csv(table, index=False)
    print("paramètres actifs :", params)

    sens = sensitivity_summary(df, params, list(TARGET_NAMES))
    sens.to_csv(out / "sensitivity.csv", index=False)
    imp = param_importance(df, params, list(TARGET_NAMES))
    imp.to_csv(out / "importance.csv")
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
