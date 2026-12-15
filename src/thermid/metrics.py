"""Fonction de perte et métriques d'évaluation par indicateur et par famille."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from thermid.data import TARGET_FAMILY, TARGET_NAMES, TARGET_UNITS


def family_weights() -> torch.Tensor:
    """Poids de perte : chaque **famille** (HLC, Hb, CDT) pèse 1, répartie entre ses membres.

    → HLC : 1/3 ; HLC_ext, HLC_mit : 1/6 ; τb, τn, τ∞ : 1/9 chacun.
    """
    fam = [TARGET_FAMILY[n] for n in TARGET_NAMES]
    w = torch.tensor([1.0 / fam.count(f) for f in fam])
    return w / w.sum()


class LogSpaceLoss(torch.nn.Module):
    """Perte en espace logarithmique, standardisée par indicateur.

    ``L_mean = Σ_k w_k · ((log ŷ_k − log y_k) / σ_k)²`` où ``σ_k`` est l'écart-type de
    ``log y_k`` sur le train : chaque indicateur contribue à la même échelle, et
    l'erreur log est une erreur **relative** (cohérente avec le MAPE).

    La tête d'incertitude est entraînée par vraisemblance gaussienne sur les résidus
    **détachés** : elle apprend à prédire l'erreur sans dégrader la précision de la
    moyenne (découplage moyenne / variance).
    """

    def __init__(self, log_std: torch.Tensor, nll_weight: float = 0.1) -> None:
        super().__init__()
        self.register_buffer("log_std", log_std.float())
        self.register_buffer("w", family_weights())
        self.nll_weight = nll_weight

    def forward(
        self, y_pred: torch.Tensor, log_var: torch.Tensor, y_true: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r = (y_pred.float().log() - y_true.float().log()) / self.log_std  # (B, 6)
        mse = (r.pow(2) * self.w).sum(dim=1).mean()
        r_det = r.detach()
        nll = 0.5 * (log_var + r_det.pow(2) * torch.exp(-log_var))
        nll = (nll * self.w).sum(dim=1).mean()
        return mse + self.nll_weight * nll, mse


# --------------------------------------------------------------------------------------
# Métriques
# --------------------------------------------------------------------------------------


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Métriques par indicateur.

    Colonnes : MAE (unité physique), RMSE, MAPE (%), médiane de l'erreur relative (%),
    P90 de l'erreur relative (%), R², et R² du modèle « moyenne » (= 0 par définition)
    remplacé par le **gain de MAE vs. la prédiction constante** (skill, %).
    """
    rows = []
    for k, name in enumerate(TARGET_NAMES):
        t, p = y_true[:, k].astype(np.float64), y_pred[:, k].astype(np.float64)
        err = p - t
        ape = np.abs(err) / np.abs(t) * 100
        ss_res, ss_tot = np.sum(err**2), np.sum((t - t.mean()) ** 2)
        mae_const = np.mean(np.abs(t - np.median(t)))
        rows.append(
            {
                "indicateur": name,
                "famille": TARGET_FAMILY[name],
                "unité": TARGET_UNITS[name],
                "MAE": np.mean(np.abs(err)),
                "RMSE": np.sqrt(np.mean(err**2)),
                "MAPE_%": ape.mean(),
                "MedAPE_%": np.median(ape),
                "P90_APE_%": np.percentile(ape, 90),
                "R2": 1 - ss_res / ss_tot,
                "gain_MAE_vs_constante_%": (1 - np.mean(np.abs(err)) / mae_const) * 100,
            }
        )
    return pd.DataFrame(rows).set_index("indicateur")


def family_metrics(per_target: pd.DataFrame) -> pd.DataFrame:
    """Agrège les métriques par famille physique (moyenne des membres)."""
    cols = ["MAPE_%", "MedAPE_%", "P90_APE_%", "R2", "gain_MAE_vs_constante_%"]
    return per_target.groupby("famille", sort=False)[cols].mean()


def physics_violations(y_pred: np.ndarray, tol: float = 1e-3) -> dict[str, float]:
    """Taux (%) de violations des contraintes physiques dans les prédictions."""
    hlc, ext, mit, tb, tn, ti = (y_pred[:, k] for k in range(6))
    return {
        "HLC ≠ ext + mit": float(np.mean(np.abs(hlc - ext - mit) > tol * np.abs(hlc)) * 100),
        "valeur ≤ 0": float(np.mean((y_pred <= 0).any(axis=1)) * 100),
        "ordre τn < τ∞ < τb": float(np.mean(~((tn < ti) & (ti < tb))) * 100),
    }


def coverage(
    y_true: np.ndarray, y_pred: np.ndarray, sigma_log: np.ndarray, z: float = 1.96
) -> pd.Series:
    """Couverture empirique de l'intervalle ``exp(log ŷ ± z σ)`` (calibration, %)."""
    r = np.abs(np.log(y_true) - np.log(y_pred))
    return pd.Series(
        (r <= z * sigma_log).mean(axis=0) * 100, index=list(TARGET_NAMES), name="couverture_95_%"
    )
