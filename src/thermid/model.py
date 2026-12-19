"""Les modèles : deux baselines et le CNN avec sa tête physique.

::

    T(t), U(t) ──► CNN 1D (6 blocs, zoom ×1 → ×32) ──► moyenne · max · valeur finale
               ──► MLP ──► tête physique ──► HLC, HLC_ext, HLC_mit, τb, τn, τ∞

La tête physique impose **par construction** les règles vérifiées dans 100 % des
données : ``HLC = HLC_ext + HLC_mit``, valeurs positives et ``τn < τ∞ < τb``.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

# --------------------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------------------


class MedianBaseline:
    """Répond toujours la médiane du train : le score à battre."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> MedianBaseline:
        """Mémorise la médiane de chaque indicateur sur le train."""
        self.median_ = np.median(y, axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Répond la médiane pour chaque simulation."""
        return np.tile(self.median_, (X.shape[0], 1))


class BoostingBaseline:
    """Méthode classique : gradient boosting sur les 8 indices simples, un modèle par
    indicateur, cible en log (erreur relative)."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> BoostingBaseline:
        """Entraîne un modèle par indicateur, sur le logarithme de la cible."""
        self.models_ = [
            HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=0).fit(
                X, np.log(y[:, k])
            )
            for k in range(y.shape[1])
        ]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prédit les six indicateurs (retour à l'échelle physique)."""
        return np.exp(np.column_stack([m.predict(X) for m in self.models_]))


# --------------------------------------------------------------------------------------
# CNN
# --------------------------------------------------------------------------------------


class PhysicsHead(nn.Module):
    """Transforme 5 sorties libres en 6 indicateurs qui respectent la physique.

    * ``HLC = exp(p0)``, ``HLC_ext = sigmoid(p1) · HLC``, ``HLC_mit = HLC − HLC_ext``
    * ``τn = exp(p2)``, ``τ∞ = τn + exp(p3)``, ``τb = τ∞ + exp(p4)``

    ``loc``/``scale`` (moyenne et écart-type de ``p`` sur le train) font démarrer le
    réseau sur le bâtiment moyen.
    """

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, 5)
        nn.init.normal_(self.linear.weight, std=1e-3)
        nn.init.zeros_(self.linear.bias)
        self.register_buffer("loc", torch.zeros(5))
        self.register_buffer("scale", torch.ones(5))

    @staticmethod
    def targets_to_params(y: torch.Tensor) -> torch.Tensor:
        """Opération inverse : indicateurs → 5 paramètres."""
        hlc, ext, _mit, tb, tn, ti = y.unbind(dim=1)
        share = (ext / hlc).clamp(1e-4, 1 - 1e-4)
        return torch.stack(
            [
                hlc.log(),
                torch.log(share / (1 - share)),
                tn.log(),
                (ti - tn).clamp_min(1e-4).log(),
                (tb - ti).clamp_min(1e-4).log(),
            ],
            dim=1,
        )

    def set_stats(self, y_train: torch.Tensor) -> None:
        """Centre et réduit les paramètres libres à partir des cibles du train."""
        p = self.targets_to_params(y_train.float())
        self.loc.copy_(p.mean(dim=0))
        self.scale.copy_(p.std(dim=0).clamp_min(1e-3))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        p = (self.loc + self.scale * self.linear(h).float()).clamp(-20.0, 20.0)
        hlc = p[:, 0].exp()
        ext = torch.sigmoid(p[:, 1]) * hlc
        tn = p[:, 2].exp()
        ti = tn + p[:, 3].exp()
        tb = ti + p[:, 4].exp()
        return torch.stack([hlc, ext, hlc - ext, tb, tn, ti], dim=1)


class ConvBlock(nn.Module):
    """Deux convolutions dilatées + raccourci (bloc résiduel)."""

    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ThermalCNN(nn.Module):
    """CNN 1D qui lit les courbes et prédit les 6 indicateurs.

    Les dilatations doublent à chaque bloc (1, 2, 4, …, 32) : le dernier bloc voit
    toute la fenêtre de 8 h, du détail des commutations à la tendance lente.
    """

    def __init__(
        self,
        in_channels: int = 2,
        channels: int = 64,
        n_blocks: int = 6,
        hidden: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = nn.Conv1d(in_channels, channels, kernel_size=5, padding=2)
        self.blocks = nn.Sequential(*[ConvBlock(channels, 2**i, dropout) for i in range(n_blocks)])
        self.mlp = nn.Sequential(
            nn.Linear(3 * channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.head = PhysicsHead(hidden)
        # normalisation des entrées, fixée sur le train
        self.register_buffer("x_mean", torch.zeros(1, in_channels, 1))
        self.register_buffer("x_std", torch.ones(1, in_channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem((x - self.x_mean) / self.x_std))  # (B, C, L)
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2), h[:, :, -1]], dim=1)
        return self.head(torch.nn.functional.gelu(self.mlp(pooled)))


def log_mse_loss(y_pred: torch.Tensor, y_true: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """Erreur quadratique sur ``log y``, divisée par l'écart-type de chaque indicateur.

    En log, l'erreur est relative (en %) : les 6 indicateurs comptent autant, qu'ils
    soient en W/K ou en heures.
    """
    r = (y_pred.float().log() - y_true.float().log()) / log_std
    return r.pow(2).mean()


def count_parameters(model: nn.Module) -> int:
    """Nombre de paramètres entraînables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
