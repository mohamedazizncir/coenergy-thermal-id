"""Données : conversion des batchs ``.pt`` en cache NumPy, chargement et découpage.

Pipeline
--------
``batch_*.pt`` (pickle torch, 50 000 simulations chacun)
    → :func:`build_cache` : ré-ordonnancement des cibles, écriture de tableaux ``.npy``
      contigus (température **brute** : l'arrondi capteur 0,1 °C de l'énoncé est appliqué
      à la volée par :func:`thermid.features.sensor_model`, ce qui permet l'ablation
      « capteur idéal »)
    → :func:`load_dataset` : lecture *memory-mapped* (quelques secondes, pas de pickle)
    → :func:`split_by_batch` : train / val / test disjoints par fichier

Le cache évite de re-désérialiser 4 Go de pickles à chaque session et permet de
travailler sur un sous-échantillon sans tout charger en RAM.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Ordre canonique des 6 indicateurs prédits.
TARGET_NAMES: tuple[str, ...] = ("HLC", "HLC_ext", "HLC_mit", "tau_b", "tau_n", "tau_inf")
#: Famille physique de chaque indicateur (pour les métriques agrégées).
TARGET_FAMILY: dict[str, str] = {
    "HLC": "HLC",
    "HLC_ext": "Hb",
    "HLC_mit": "Hb",
    "tau_b": "CDT",
    "tau_n": "CDT",
    "tau_inf": "CDT",
}
TARGET_UNITS: dict[str, str] = {
    n: ("W/K" if TARGET_FAMILY[n] != "CDT" else "h") for n in TARGET_NAMES
}

_ARRAYS = ("T", "U", "y", "sol", "batch")


@dataclass
class ThermalDataset:
    """Jeu de données complet (ou sous-ensemble) en tableaux NumPy.

    Attributes:
        T: Température intérieure brute (non arrondie), ``(N, L)`` en °C.
        U: Sollicitation (puissance injectée), ``(N, L)`` en W.
        y: Cibles ``(N, 6)`` dans l'ordre :data:`TARGET_NAMES`.
        sol: Paramètres de sollicitation ``(N, P)``.
        batch: Numéro du fichier source (1..40) de chaque simulation, ``(N,)``.
        sol_names: Noms des ``P`` paramètres de sollicitation.
        dt_hours: Pas de temps en heures.
    """

    T: np.ndarray
    U: np.ndarray
    y: np.ndarray
    sol: np.ndarray
    batch: np.ndarray
    sol_names: list[str] = field(default_factory=list)
    dt_hours: float = 2.0 / 60.0

    def __len__(self) -> int:
        return int(self.y.shape[0])

    @property
    def seq_len(self) -> int:
        """Nombre de pas de temps par simulation."""
        return int(self.T.shape[1])

    @property
    def time_hours(self) -> np.ndarray:
        """Axe des temps en heures."""
        return np.arange(self.seq_len) * self.dt_hours

    def subset(self, idx: np.ndarray) -> ThermalDataset:
        """Sous-ensemble chargé en RAM (copie contiguë)."""
        idx = np.sort(np.asarray(idx))
        return ThermalDataset(
            T=np.ascontiguousarray(self.T[idx]),
            U=np.ascontiguousarray(self.U[idx]),
            y=np.ascontiguousarray(self.y[idx]),
            sol=np.ascontiguousarray(self.sol[idx]),
            batch=np.ascontiguousarray(self.batch[idx]),
            sol_names=list(self.sol_names),
            dt_hours=self.dt_hours,
        )


def _batch_number(path: Path) -> int:
    match = re.search(r"batch_(\d+)\.pt$", path.name)
    if match is None:
        raise ValueError(f"Nom de batch inattendu : {path.name}")
    return int(match.group(1))


def _dt_from_folder_name(name: str) -> float:
    """Extrait le pas de temps (h) du nom de simulation, ex. ``..._dt2min`` → 1/30 h."""
    match = re.search(r"dt(\d+)min", name)
    return int(match.group(1)) / 60.0 if match else 2.0 / 60.0


def build_cache(raw_dir: str | Path, cache_dir: str | Path, power_decimals: int = 1) -> Path:
    """Convertit les batchs ``.pt`` en tableaux ``.npy`` contigus (une seule fois).

    La température est stockée brute ; ``U`` est arrondie à 0,1 W comme dans l'énoncé
    (sans effet pratique). L'arrondi de Tint à 0,1 °C (``round(decimals=1)`` de
    l'énoncé) est appliqué au moment de l'entraînement / de l'évaluation.

    Args:
        raw_dir: Dossier contenant ``batch_*.pt``.
        cache_dir: Dossier de sortie du cache.
        power_decimals: Décimales conservées sur U.

    Returns:
        Le chemin du cache.
    """
    import torch  # import local : la lecture du cache ne dépend pas de torch

    from thermid.util_assessement import load_single_batch

    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)
    files = sorted(raw_dir.glob("batch_*.pt"), key=_batch_number)
    if not files:
        raise FileNotFoundError(f"Aucun batch_*.pt dans {raw_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    first = load_single_batch(files[0])
    n_per = first.HLC.shape[0]
    seq_len = first.indoor_temperature.shape[1]
    n_sol = first.solicitation.shape[1]
    hb_labels = list(first.Hb_labels)
    n_total = n_per * len(files)  # ajusté à la fin si un batch est plus court

    mm = {
        "T": np.lib.format.open_memmap(cache_dir / "T.npy", "w+", np.float32, (n_total, seq_len)),
        "U": np.lib.format.open_memmap(cache_dir / "U.npy", "w+", np.float32, (n_total, seq_len)),
        "y": np.lib.format.open_memmap(cache_dir / "y.npy", "w+", np.float32, (n_total, 6)),
        "sol": np.lib.format.open_memmap(cache_dir / "sol.npy", "w+", np.float32, (n_total, n_sol)),
        "batch": np.lib.format.open_memmap(cache_dir / "batch.npy", "w+", np.int16, (n_total,)),
    }
    i_ext, i_mit = hb_labels.index("HLC_ext"), hb_labels.index("HLC_mit")

    offset = 0
    for k, path in enumerate(files):
        sim = first if k == 0 else load_single_batch(path)
        n = sim.HLC.shape[0]
        sl = slice(offset, offset + n)
        mm["T"][sl] = sim.indoor_temperature.numpy()
        mm["U"][sl] = sim.indoor_U.round(decimals=power_decimals).numpy()
        y = torch.stack(
            [
                sim.HLC,
                sim.Hb[:, i_ext],
                sim.Hb[:, i_mit],
                sim.CDT[:, 0],
                sim.CDT[:, 1],
                sim.CDT[:, 2],
            ],
            dim=1,
        )
        mm["y"][sl] = y.numpy()
        mm["sol"][sl] = sim.solicitation.numpy()
        mm["batch"][sl] = _batch_number(path)
        offset += n
        print(f"  {path.name}: {n} simulations (total {offset})")

    for arr in mm.values():
        arr.flush()
    meta = {
        "n": offset,
        "seq_len": seq_len,
        "dt_hours": _dt_from_folder_name(raw_dir.name),
        "sol_names": list(first.solicitation_field_names),
        "hb_labels_raw": hb_labels,
        "target_names": list(TARGET_NAMES),
        "power_decimals": power_decimals,
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return cache_dir


def load_dataset(cache_dir: str | Path, mmap: bool = True) -> ThermalDataset:
    """Charge le cache (memory-mapped par défaut : instantané, RAM minimale)."""
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    n = meta["n"]
    mode = "r" if mmap else None
    arrays = {k: np.load(cache_dir / f"{k}.npy", mmap_mode=mode)[:n] for k in _ARRAYS}
    return ThermalDataset(**arrays, sol_names=meta["sol_names"], dt_hours=float(meta["dt_hours"]))


@dataclass(frozen=True)
class Split:
    """Indices train / val / test."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def split_by_batch(
    batch: np.ndarray,
    val_batches: tuple[int, ...] = (33, 34, 35, 36),
    test_batches: tuple[int, ...] = (37, 38, 39, 40),
    train_fraction: float = 1.0,
    seed: int = 0,
) -> Split:
    """Découpe par fichier source : aucune simulation partagée entre ensembles.

    Args:
        batch: Numéro de batch de chaque simulation.
        val_batches: Batchs réservés à la validation (sélection de modèle).
        test_batches: Batchs réservés au test (utilisés une seule fois).
        train_fraction: Fraction du train conservée (expériences rapides / courbe de données).
        seed: Graine du sous-échantillonnage.
    """
    batch = np.asarray(batch)
    is_val = np.isin(batch, val_batches)
    is_test = np.isin(batch, test_batches)
    train = np.flatnonzero(~is_val & ~is_test)
    if train_fraction < 1.0:
        rng = np.random.default_rng(seed)
        train = np.sort(rng.choice(train, int(len(train) * train_fraction), replace=False))
    return Split(train=train, val=np.flatnonzero(is_val), test=np.flatnonzero(is_test))
