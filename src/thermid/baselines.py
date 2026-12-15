"""Baselines de référence, toutes ajustées en espace log (erreur relative).

1. **Constante** : médiane du train — le plancher à battre.
2. **1R1C seul** : estimation physique naïve (H et τ du fit 1R1C), calibrée par une
   régression log-log — montre ce qu'un modèle physique simple peut identifier en 8 h.
3. **Ridge** sur les 17 descripteurs physiques (+ log) — linéaire, interprétable.
4. **Gradient boosting** (``HistGradientBoostingRegressor``) sur les mêmes descripteurs —
   la meilleure approche « features + ML classique ».
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from thermid.features import PHYSICS_FEATURE_NAMES


def _design(F: np.ndarray) -> np.ndarray:
    """Descripteurs + leur log signé (relations multiplicatives en physique)."""
    return np.hstack([F, np.sign(F) * np.log1p(np.abs(F))])


@dataclass
class ConstantBaseline:
    median_: np.ndarray | None = None

    def fit(self, F: np.ndarray, y: np.ndarray) -> ConstantBaseline:
        self.median_ = np.median(y, axis=0)
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        return np.tile(self.median_, (F.shape[0], 1))


class RC1Baseline:
    """Régression log-log de chaque cible sur (H, τ, C) estimés par le fit 1R1C."""

    cols = [PHYSICS_FEATURE_NAMES.index(c) for c in ("rc_H", "rc_tau", "rc_C")]

    def fit(self, F: np.ndarray, y: np.ndarray) -> RC1Baseline:
        X = np.log(np.clip(np.abs(F[:, self.cols]), 1e-3, None))
        self.model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
        self.model.fit(X, np.log(y))
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        X = np.log(np.clip(np.abs(F[:, self.cols]), 1e-3, None))
        return np.exp(self.model.predict(X))


class RidgeBaseline:
    def fit(self, F: np.ndarray, y: np.ndarray) -> RidgeBaseline:
        self.model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
        self.model.fit(_design(F), np.log(y))
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        return np.exp(self.model.predict(_design(F)))


class GBMBaseline:
    """Un ``HistGradientBoostingRegressor`` par indicateur (cibles en log)."""

    def __init__(self, max_iter: int = 400, learning_rate: float = 0.08, seed: int = 0) -> None:
        self.kw = dict(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=63,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )

    def fit(self, F: np.ndarray, y: np.ndarray) -> GBMBaseline:
        ly = np.log(y)
        self.models = [
            HistGradientBoostingRegressor(**self.kw).fit(F, ly[:, k]) for k in range(y.shape[1])
        ]
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        return np.exp(np.column_stack([m.predict(F) for m in self.models]))


BASELINES = {
    "Constante (médiane)": ConstantBaseline,
    "1R1C (physique simple)": RC1Baseline,
    "Ridge (17 descripteurs)": RidgeBaseline,
    "Gradient boosting (17 descripteurs)": GBMBaseline,
}
