"""Entraînement, inférence et sauvegarde des modèles.

Les données d'entraînement tiennent en RAM (``float32``) ; les batchs sont formés par
indexation aléatoire puis transférés sur GPU, où sont appliqués le modèle de capteur
(arrondi 0,1 °C) et la construction des canaux. Pas de ``DataLoader`` multi-processus :
c'est à la fois plus simple et plus rapide pour des tenseurs déjà en mémoire.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from thermid.data import ThermalDataset
from thermid.features import make_channels, physics_features, sensor_model
from thermid.metrics import LogSpaceLoss
from thermid.models import ThermalNet


@dataclass
class ModelConfig:
    channels: int = 64
    n_blocks: int = 6
    kernel_size: int = 3
    use_gru: bool = True
    gru_hidden: int = 64
    hidden: int = 256
    dropout: float = 0.1
    use_physics_features: bool = True


@dataclass
class TrainConfig:
    name: str = "thermalnet"
    seed: int = 0
    train_fraction: float = 1.0
    val_batches: tuple[int, ...] = (33, 34, 35, 36)
    test_batches: tuple[int, ...] = (37, 38, 39, 40)
    temp_decimals: int | None = 1  # résolution capteur (énoncé : 0,1 °C) ; None = idéal
    seq_hours: float | None = None  # tronque l'essai (étude de durée) ; None = 8 h
    epochs: int = 12
    batch_size: int = 512
    lr: float = 2e-3
    weight_decay: float = 1e-4
    nll_weight: float = 0.1
    patience: int = 4
    amp: bool = True
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        model = ModelConfig(**raw.pop("model", {}))
        for key in ("val_batches", "test_batches"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(**raw, model=model)

    def to_dict(self) -> dict:
        return asdict(self)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _seq_len(ds: ThermalDataset, cfg: TrainConfig) -> int:
    if cfg.seq_hours is None:
        return ds.seq_len
    return min(ds.seq_len, int(round(cfg.seq_hours / ds.dt_hours)))


class Batcher:
    """Prépare les tenseurs d'entrée d'un sous-ensemble (en RAM) pour un modèle donné."""

    def __init__(self, ds: ThermalDataset, cfg: TrainConfig, device: torch.device) -> None:
        L = _seq_len(ds, cfg)
        self.T = torch.from_numpy(np.ascontiguousarray(ds.T[:, :L]))
        self.U = torch.from_numpy(np.ascontiguousarray(ds.U[:, :L]))
        self.y = torch.from_numpy(np.ascontiguousarray(ds.y))
        self.scalars = (
            torch.from_numpy(
                physics_features(ds.T[:, :L], ds.U[:, :L], ds.dt_hours, cfg.temp_decimals)
            )
            if cfg.model.use_physics_features
            else None
        )
        self.dt = ds.dt_hours
        self.cfg = cfg
        self.device = device

    def __len__(self) -> int:
        return self.y.shape[0]

    def get(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        dev = self.device
        T = sensor_model(self.T[idx].to(dev, non_blocking=True), self.cfg.temp_decimals)
        x = make_channels(T, self.U[idx].to(dev, non_blocking=True), self.dt)
        s = self.scalars[idx].to(dev) if self.scalars is not None else None
        return x, s, self.y[idx].to(dev)


def build_model(cfg: TrainConfig, train: Batcher) -> ThermalNet:
    """Instancie le modèle et fixe ses statistiques de normalisation sur le train."""
    m = cfg.model
    n_scalar = train.scalars.shape[1] if train.scalars is not None else 0
    model = ThermalNet(
        in_channels=4,
        n_scalar=n_scalar,
        channels=m.channels,
        n_blocks=m.n_blocks,
        kernel_size=m.kernel_size,
        use_gru=m.use_gru,
        gru_hidden=m.gru_hidden,
        hidden=m.hidden,
        dropout=m.dropout,
    )
    # statistiques d'entrée sur un échantillon du train
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(train), generator=g)[:20_000]
    x, s, y = train.get(idx)
    model.x_mean.copy_(x.mean(dim=(0, 2), keepdim=True).cpu())
    model.x_std.copy_(x.std(dim=(0, 2), keepdim=True).clamp_min(1e-3).cpu())
    if s is not None:
        model.s_mean.copy_(s.mean(dim=0).cpu())
        model.s_std.copy_(s.std(dim=0).clamp_min(1e-6).cpu())
    model.head.set_stats(train.y)
    return model


@torch.no_grad()
def predict(
    model: ThermalNet, data: Batcher, batch_size: int = 4096
) -> tuple[np.ndarray, np.ndarray]:
    """Prédit ``(y_pred, sigma_log)`` pour tout un ensemble."""
    model.eval()
    preds, sigmas = [], []
    for s in range(0, len(data), batch_size):
        idx = torch.arange(s, min(s + batch_size, len(data)))
        x, sc, _ = data.get(idx)
        with torch.autocast(data.device.type, enabled=data.device.type == "cuda"):
            y, lv = model(x, sc)
        preds.append(y.float().cpu())
        sigmas.append(lv.float().mul(0.5).exp().cpu())
    sig = torch.cat(sigmas).numpy() * model.log_std.cpu().numpy()  # → σ de log(y)
    return torch.cat(preds).numpy(), sig


def fit(
    cfg: TrainConfig,
    train_ds: ThermalDataset,
    val_ds: ThermalDataset,
    out_dir: str | Path,
    device: torch.device | None = None,
    log_every: int = 200,
) -> tuple[ThermalNet, list[dict]]:
    """Entraîne un :class:`ThermalNet` et sauvegarde le meilleur checkpoint (validation).

    Returns:
        Le modèle (meilleurs poids) et l'historique par époque.
    """
    set_seed(cfg.seed)
    device = device or get_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train, val = Batcher(train_ds, cfg, device), Batcher(val_ds, cfg, device)
    print(
        f"[{cfg.name}] données prêtes en {time.time() - t0:.0f}s"
        f" — train {len(train):,} / val {len(val):,}"
    )

    model = build_model(cfg, train).to(device)
    log_std = torch.log(train.y).std(dim=0)
    model.log_std.copy_(log_std.to(device))
    loss_fn = LogSpaceLoss(log_std, cfg.nll_weight).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train) / cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch, pct_start=0.1
    )
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, wait, history = float("inf"), 0, []
    val_idx = torch.arange(len(val))
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(train))
        t_ep, run = time.time(), 0.0
        for step in range(steps_per_epoch):
            idx = perm[step * cfg.batch_size : (step + 1) * cfg.batch_size]
            x, s, y = train.get(idx)
            with torch.autocast(device.type, enabled=use_amp):
                y_hat, lv = model(x, s)
            loss, mse = loss_fn(y_hat, lv, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += mse.item()
            if log_every and (step + 1) % log_every == 0:
                print(
                    f"  ep {epoch} step {step + 1}/{steps_per_epoch} mse {run / (step + 1):.4f}",
                    flush=True,
                )

        # validation
        model.eval()
        with torch.no_grad():
            vals = []
            for s0 in range(0, len(val), 4096):
                idx = val_idx[s0 : s0 + 4096]
                x, s, y = val.get(idx)
                with torch.autocast(device.type, enabled=use_amp):
                    y_hat, lv = model(x, s)
                vals.append(loss_fn(y_hat, lv, y)[1].item() * len(idx))
            val_mse = sum(vals) / len(val)
        rec = {
            "epoch": epoch,
            "train_mse": run / steps_per_epoch,
            "val_mse": val_mse,
            "lr": sched.get_last_lr()[0],
            "sec": time.time() - t_ep,
        }
        history.append(rec)
        print(
            f"[{cfg.name}] epoch {epoch}: train {rec['train_mse']:.4f}"
            f" | val {val_mse:.4f} | {rec['sec']:.0f}s",
            flush=True,
        )
        if val_mse < best - 1e-5:
            best, wait = val_mse, 0
            save_checkpoint(model, cfg, out_dir / "model.pt")
        else:
            wait += 1
            if wait >= cfg.patience:
                print(f"[{cfg.name}] early stopping")
                break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    model = load_checkpoint(out_dir / "model.pt", device)
    return model, history


def save_checkpoint(model: ThermalNet, cfg: TrainConfig, path: Path) -> None:
    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> ThermalNet:
    """Recharge un modèle entraîné (config incluse dans le checkpoint)."""
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    m = ModelConfig(**cfg["model"])
    n_scalar = ckpt["state_dict"]["s_mean"].numel() if m.use_physics_features else 0
    model = ThermalNet(
        in_channels=4,
        n_scalar=n_scalar,
        channels=m.channels,
        n_blocks=m.n_blocks,
        kernel_size=m.kernel_size,
        use_gru=m.use_gru,
        gru_hidden=m.gru_hidden,
        hidden=m.hidden,
        dropout=m.dropout,
    )
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def config_from_checkpoint(path: str | Path) -> TrainConfig:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    raw = dict(ckpt["config"])
    model = ModelConfig(**raw.pop("model"))
    return TrainConfig(**raw, model=model)
