"""Architectures PyTorch.

``ThermalNet`` = encodeur temporel + tête physique.

::

    (T, U) ──► canaux [ΔT, U, E(t), ΔT/E] (4 × 240)
           ──► Stem Conv1d k=5
           ──► N blocs résiduels dilatés (1, 2, 4, 8, 16, 32) → champ réceptif ≥ 240 pas
           ──► [option] BiGRU sur la séquence sous-échantillonnée (×2)
           ──► pooling [moyenne, max, dernier pas, attention]
           ──► ⊕ descripteurs physiques scalaires (1R1C, énergie…) [option hybride]
           ──► MLP ──► PhysicsHead ──► (HLC, HLC_ext, HLC_mit, τb, τn, τ∞)
                    └─► tête d'incertitude (log-variance par indicateur)

La :class:`PhysicsHead` garantit **par construction** toutes les contraintes physiques
observées en EDA (100 % des simulations) :

* ``HLC = HLC_ext + HLC_mit`` (partage par sigmoïde) ;
* toutes les grandeurs sont > 0 (exponentielles) ;
* ``τn < τ∞ < τb`` (incréments positifs).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

#: Nombre de paramètres libres de la tête physique.
N_HEAD_PARAMS = 5
N_TARGETS = 6


class ResidualBlock(nn.Module):
    """Bloc résiduel dilaté pré-activation : (BN → GELU → Conv) × 2 + skip."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AttentionPool(nn.Module):
    """Pooling par attention additive sur l'axe temporel."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(channels, channels // 2), nn.Tanh(), nn.Linear(channels // 2, 1)
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # h: (B, L, C)
        w = torch.softmax(self.score(h).squeeze(-1), dim=1)
        return torch.einsum("bl,blc->bc", w, h)


class PhysicsHead(nn.Module):
    """Transforme 5 paramètres libres en 6 indicateurs physiquement cohérents.

    Paramétrisation (``q`` = sortie du réseau, ``loc``/``scale`` = statistiques des
    paramètres cibles sur le train, pour démarrer à la moyenne) :

    * ``HLC = exp(p0)`` ;  ``HLC_ext = σ(p1)·HLC`` ;  ``HLC_mit = HLC − HLC_ext``
    * ``τn = exp(p2)`` ;  ``τ∞ = τn + exp(p3)`` ;  ``τb = τ∞ + exp(p4)``
    """

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, N_HEAD_PARAMS)
        nn.init.normal_(self.linear.weight, std=1e-3)
        nn.init.zeros_(self.linear.bias)
        self.register_buffer("loc", torch.zeros(N_HEAD_PARAMS))
        self.register_buffer("scale", torch.ones(N_HEAD_PARAMS))

    @staticmethod
    def targets_to_params(y: torch.Tensor) -> torch.Tensor:
        """Inverse de la paramétrisation (pour initialiser ``loc``/``scale``)."""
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
        p = self.targets_to_params(y_train.float())
        self.loc.copy_(p.mean(dim=0))
        self.scale.copy_(p.std(dim=0).clamp_min(1e-3))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        p = self.loc + self.scale * self.linear(h).float()
        p = p.clamp(-20.0, 20.0)
        hlc = p[:, 0].exp()
        ext = torch.sigmoid(p[:, 1]) * hlc
        mit = hlc - ext
        tn = p[:, 2].exp()
        ti = tn + p[:, 3].exp()
        tb = ti + p[:, 4].exp()
        return torch.stack([hlc, ext, mit, tb, tn, ti], dim=1)


class ThermalNet(nn.Module):
    """Réseau multi-indicateurs.

    Args:
        in_channels: Nombre de canaux temporels d'entrée.
        n_scalar: Nombre de descripteurs physiques scalaires (0 = modèle « pur DL »).
        channels: Largeur de l'encodeur.
        n_blocks: Nombre de blocs résiduels dilatés (dilatation ``2**i``).
        kernel_size: Taille de noyau des convolutions dilatées.
        use_gru: Ajoute une BiGRU après l'encodeur convolutif.
        gru_hidden: Taille cachée (par direction) de la GRU.
        hidden: Largeur du MLP final.
        dropout: Dropout (blocs et MLP).
    """

    def __init__(
        self,
        in_channels: int = 4,
        n_scalar: int = 0,
        channels: int = 64,
        n_blocks: int = 6,
        kernel_size: int = 3,
        use_gru: bool = True,
        gru_hidden: int = 64,
        hidden: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = nn.Conv1d(in_channels, channels, kernel_size=5, padding=2)
        self.blocks = nn.Sequential(
            *[ResidualBlock(channels, kernel_size, 2**i, dropout) for i in range(n_blocks)]
        )
        self.use_gru = use_gru
        if use_gru:
            self.gru = nn.GRU(channels, gru_hidden, batch_first=True, bidirectional=True)
            seq_dim = 2 * gru_hidden
        else:
            seq_dim = channels
        self.post_norm = nn.LayerNorm(seq_dim)
        self.attn = AttentionPool(seq_dim)
        self.n_scalar = n_scalar
        pooled = 4 * seq_dim + n_scalar
        self.trunk = nn.Sequential(
            nn.Linear(pooled, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.head = PhysicsHead(hidden)
        self.logvar = nn.Linear(hidden, N_TARGETS)
        nn.init.zeros_(self.logvar.weight)
        nn.init.zeros_(self.logvar.bias)
        # normalisation des entrées (fixée sur le train)
        self.register_buffer("x_mean", torch.zeros(1, in_channels, 1))
        self.register_buffer("x_std", torch.ones(1, in_channels, 1))
        self.register_buffer("s_mean", torch.zeros(max(n_scalar, 1)))
        self.register_buffer("s_std", torch.ones(max(n_scalar, 1)))
        # écart-type de log(y) sur le train : convertit σ prédit (standardisé) en σ de log(y)
        self.register_buffer("log_std", torch.ones(N_TARGETS))

    def encode(self, x: torch.Tensor, scalars: torch.Tensor | None = None) -> torch.Tensor:
        x = (x - self.x_mean) / self.x_std
        h = self.blocks(self.stem(x))  # (B, C, L)
        if self.use_gru:
            h = F.avg_pool1d(h, kernel_size=2)  # 240 → 120 pas : GRU 2× plus rapide
            h, _ = self.gru(h.transpose(1, 2))  # (B, L', 2H)
        else:
            h = h.transpose(1, 2)
        h = self.post_norm(h)
        feats = [h.mean(dim=1), h.amax(dim=1), h[:, -1], self.attn(h)]
        if self.n_scalar:
            if scalars is None:
                raise ValueError("Ce modèle attend des descripteurs scalaires.")
            feats.append((scalars - self.s_mean) / self.s_std)
        return self.trunk(torch.cat(feats, dim=1))

    def forward(
        self, x: torch.Tensor, scalars: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retourne ``(y_pred, log_var)`` : indicateurs physiques ``(B, 6)`` et
        log-variance prédite des résidus en espace log ``(B, 6)``."""
        h = self.encode(x, scalars)
        return self.head(h), self.logvar(h.float()).clamp(-12.0, 6.0)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
