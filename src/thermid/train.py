"""Entraînement et prédiction du CNN.

Les courbes tiennent en mémoire : chaque batch est tiré au hasard, envoyé sur le GPU,
arrondi à la résolution du capteur, puis donné au réseau.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from thermid.data import ThermalDataset
from thermid.features import make_inputs, sensor_model
from thermid.model import ThermalCNN, log_mse_loss


@dataclass
class TrainConfig:
    """Tous les réglages d'un entraînement (lus depuis un fichier YAML de ``configs/``)."""

    name: str = "final"
    seed: int = 0
    train_fraction: float = 1.0  # part du train utilisée (1.0 = 1,6 M simulations)
    val_batches: tuple[int, ...] = (33, 34, 35, 36)
    test_batches: tuple[int, ...] = (37, 38, 39, 40)
    temp_decimals: int | None = 1  # résolution du capteur : 1 → 0,1 °C ; 2 → 0,01 °C
    seq_hours: float | None = None  # durée de l'essai ; None = 8 h complètes
    use_energy: bool = False  # ajoute l'énergie cumulée E(t) en entrée
    channels: int = 64
    n_blocks: int = 6
    hidden: int = 128
    dropout: float = 0.1
    epochs: int = 12
    batch_size: int = 512
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 3
    amp: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        """Lit une configuration YAML (les champs absents gardent leur valeur par défaut)."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for key in ("val_batches", "test_batches"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(**raw)

    def to_dict(self) -> dict:
        """Configuration sérialisable (listes au lieu de tuples)."""
        d = asdict(self)
        d["val_batches"], d["test_batches"] = list(self.val_batches), list(self.test_batches)
        return d


def get_device() -> torch.device:
    """GPU si disponible, sinon CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Batcher:
    """Garde un ensemble (train, val ou test) en mémoire et fabrique les batchs."""

    def __init__(self, ds: ThermalDataset, cfg: TrainConfig, device: torch.device) -> None:
        L = ds.seq_len if cfg.seq_hours is None else int(round(cfg.seq_hours / ds.dt_hours))
        self.T = torch.from_numpy(np.ascontiguousarray(ds.T[:, :L]))
        self.U = torch.from_numpy(np.ascontiguousarray(ds.U[:, :L]))
        self.y = torch.from_numpy(np.ascontiguousarray(ds.y))
        self.dt, self.cfg, self.device = ds.dt_hours, cfg, device

    def __len__(self) -> int:
        return self.y.shape[0]

    def get(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lot d'entrées (capteur simulé appliqué) et de cibles, sur le device."""
        T = sensor_model(self.T[idx].to(self.device), self.cfg.temp_decimals)
        x = make_inputs(T, self.U[idx].to(self.device), self.dt, self.cfg.use_energy)
        return x, self.y[idx].to(self.device)


def build_model(cfg: TrainConfig) -> ThermalCNN:
    """Construit le CNN décrit par la configuration."""
    return ThermalCNN(
        in_channels=3 if cfg.use_energy else 2,
        channels=cfg.channels,
        n_blocks=cfg.n_blocks,
        hidden=cfg.hidden,
        dropout=cfg.dropout,
    )


@torch.no_grad()
def predict(model: ThermalCNN, data: Batcher, batch_size: int = 4096) -> np.ndarray:
    """Prédit les 6 indicateurs pour tout un ensemble, ``(N, 6)``."""
    model.eval()
    out = []
    for s in range(0, len(data), batch_size):
        x, _ = data.get(torch.arange(s, min(s + batch_size, len(data))))
        with torch.autocast(data.device.type, enabled=data.device.type == "cuda"):
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def fit(
    cfg: TrainConfig, train_ds: ThermalDataset, val_ds: ThermalDataset, out_dir: str | Path
) -> tuple[ThermalCNN, list[dict]]:
    """Entraîne le CNN, garde les poids du meilleur score de validation."""
    torch.manual_seed(cfg.seed)
    device = get_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val = Batcher(train_ds, cfg, device), Batcher(val_ds, cfg, device)
    print(f"[{cfg.name}] train {len(train):,} / val {len(val):,} simulations — {device}")

    model = build_model(cfg)
    # statistiques de normalisation, calculées sur le train uniquement
    x, _ = train.get(torch.randperm(len(train))[:20_000])
    model.x_mean.copy_(x.mean(dim=(0, 2), keepdim=True).cpu())
    model.x_std.copy_(x.std(dim=(0, 2), keepdim=True).clamp_min(1e-3).cpu())
    model.head.set_stats(train.y)
    log_std = torch.log(train.y).std(dim=0).to(device)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = math.ceil(len(train) / cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps, pct_start=0.1
    )
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, wait, history = float("inf"), 0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm, t0, total = torch.randperm(len(train)), time.time(), 0.0
        for step in range(steps):
            x, y = train.get(perm[step * cfg.batch_size : (step + 1) * cfg.batch_size])
            with torch.autocast(device.type, enabled=use_amp):
                loss = log_mse_loss(model(x), y, log_std)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()

        y_val = torch.from_numpy(predict(model, val)).to(device)
        val_loss = log_mse_loss(y_val, val.y.to(device), log_std).item()
        rec = {"epoch": epoch, "train": total / steps, "val": val_loss, "sec": time.time() - t0}
        history.append(rec)
        print(
            f"[{cfg.name}] époque {epoch}: train {rec['train']:.4f} | val {val_loss:.4f}"
            f" | {rec['sec']:.0f}s",
            flush=True,
        )
        if val_loss < best - 1e-5:
            best, wait = val_loss, 0
            ckpt = {"config": cfg.to_dict(), "state_dict": model.state_dict()}
            torch.save(ckpt, out_dir / "model.pt")
        else:
            wait += 1
            if wait >= cfg.patience:
                print(f"[{cfg.name}] arrêt anticipé")
                break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8"
    )
    return load_model(out_dir / "model.pt", device), history


def load_model(path: str | Path, device: torch.device | None = None) -> ThermalCNN:
    """Recharge un CNN entraîné (sa configuration est enregistrée avec les poids)."""
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = TrainConfig(**ckpt["config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
