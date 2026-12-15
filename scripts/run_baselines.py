"""Ajuste les baselines (constante, 1R1C, ridge, gradient boosting) et les évalue sur le test.

Usage :
    uv run python scripts/run_baselines.py --train-size 400000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from thermid.baselines import BASELINES
from thermid.data import load_dataset, split_by_batch
from thermid.features import physics_features
from thermid.metrics import regression_metrics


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
    t0 = time.time()
    F_tr = physics_features(ds.T[tr], ds.U[tr], ds.dt_hours)
    F_te = physics_features(ds.T[split.test], ds.U[split.test], ds.dt_hours)
    np.savez_compressed(args.out / "features.npz", F_tr=F_tr, F_te=F_te, tr=tr)
    print(f"descripteurs : {time.time() - t0:.0f}s")
    y_tr, y_te = ds.y[tr], ds.y[split.test]
    for name, cls in BASELINES.items():
        t0 = time.time()
        pred = cls().fit(F_tr, y_tr).predict(F_te)
        m = regression_metrics(y_te, pred)
        slug = name.split(" ")[0].lower()
        m.to_csv(args.out / f"{slug}_metrics.csv")
        np.save(args.out / f"{slug}_pred.npy", pred.astype(np.float32))
        print(
            f"--- {name} ({time.time() - t0:.0f}s)\n"
            f"{m[['MAE', 'MAPE_%', 'R2']].round(3).to_string()}"
        )


if __name__ == "__main__":
    main()
