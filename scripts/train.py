"""Entraîne le CNN décrit par un fichier de configuration, puis l'évalue sur le test.

Usage :
    uv run python scripts/train.py --config configs/final.yaml

Sorties dans artifacts/runs/<name>/ : model.pt, history.json, config.yaml,
test_metrics.csv et test_predictions.npz (vrai, prédit, réglages de l'essai).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from thermid.data import load_dataset, split_by_batch
from thermid.evaluate import family_metrics, metrics, physics_violations
from thermid.train import Batcher, TrainConfig, fit, get_device, predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/runs"))
    args = parser.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    out = args.out / cfg.name
    ds = load_dataset(args.cache)
    split = split_by_batch(
        ds.batch, cfg.val_batches, cfg.test_batches, train_fraction=cfg.train_fraction
    )
    model, _ = fit(cfg, ds.subset(split.train), ds.subset(split.val), out)

    test = ds.subset(split.test)
    y_pred = predict(model, Batcher(test, cfg, get_device()))
    m = metrics(test.y, y_pred)
    m.to_csv(out / "test_metrics.csv")
    np.savez_compressed(
        out / "test_predictions.npz",
        y_true=test.y,
        y_pred=y_pred,
        sol=np.asarray(test.sol),
        sol_names=np.array(ds.sol_names),
    )
    print(m.round(3).to_string())
    print(family_metrics(m).round(3).to_string())
    print("violations des règles physiques (%) :", physics_violations(y_pred))


if __name__ == "__main__":
    main()
