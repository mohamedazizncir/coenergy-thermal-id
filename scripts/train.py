"""Entraîne un ThermalNet à partir d'une configuration YAML, puis l'évalue sur le test.

Usage :
    uv run python scripts/train.py --config configs/final.yaml

Sorties dans artifacts/runs/<name>/ : model.pt, history.json, config.yaml,
test_metrics.csv, test_predictions.npz.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from thermid.data import load_dataset, split_by_batch
from thermid.metrics import family_metrics, physics_violations, regression_metrics
from thermid.train import Batcher, TrainConfig, fit, get_device, predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/runs"))
    args = parser.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    out = args.out / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    cfg_dict = cfg.to_dict() | {
        "val_batches": list(cfg.val_batches),
        "test_batches": list(cfg.test_batches),
    }
    (out / "config.yaml").write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    ds = load_dataset(args.cache)
    split = split_by_batch(
        ds.batch,
        cfg.val_batches,
        cfg.test_batches,
        train_fraction=cfg.train_fraction,
        seed=cfg.seed,
    )
    model, _ = fit(cfg, ds.subset(split.train), ds.subset(split.val), out)

    test = ds.subset(split.test)
    y_pred, sigma = predict(model, Batcher(test, cfg, get_device()))
    m = regression_metrics(test.y, y_pred)
    m.to_csv(out / "test_metrics.csv")
    np.savez_compressed(
        out / "test_predictions.npz", y_true=test.y, y_pred=y_pred, sigma=sigma, idx=split.test
    )
    print(m.round(3).to_string())
    print(family_metrics(m).round(3).to_string())
    print(physics_violations(y_pred))


if __name__ == "__main__":
    main()
