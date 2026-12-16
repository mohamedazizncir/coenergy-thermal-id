"""Évalue les deux baselines (médiane, gradient boosting sur 8 indices) sur le test.

Usage :
    uv run python scripts/run_baselines.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from thermid.data import load_dataset, split_by_batch
from thermid.evaluate import metrics
from thermid.features import simple_features
from thermid.model import BoostingBaseline, MedianBaseline

BASELINES = {"median": MedianBaseline, "boosting": BoostingBaseline}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/baselines"))
    parser.add_argument("--train-size", type=int, default=400_000)
    parser.add_argument("--val-batches", type=int, nargs="+", default=[33, 34, 35, 36])
    parser.add_argument("--test-batches", type=int, nargs="+", default=[37, 38, 39, 40])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.cache)
    split = split_by_batch(ds.batch, tuple(args.val_batches), tuple(args.test_batches))
    rng = np.random.default_rng(0)
    tr = np.sort(rng.choice(split.train, min(args.train_size, len(split.train)), replace=False))
    X_tr = simple_features(ds.T[tr], ds.U[tr], ds.dt_hours)
    X_te = simple_features(ds.T[split.test], ds.U[split.test], ds.dt_hours)
    for name, cls in BASELINES.items():
        pred = cls().fit(X_tr, ds.y[tr]).predict(X_te)
        m = metrics(ds.y[split.test], pred)
        m.to_csv(args.out / f"{name}_metrics.csv")
        print(f"--- {name}\n{m.round(3).to_string()}")


if __name__ == "__main__":
    main()
