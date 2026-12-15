"""Chargeur fourni par coEnergy (conservé tel quel, seules les annotations de style diffèrent)."""

import glob
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import List, Union  # noqa: UP035

import torch

datatype = torch.float32


@dataclass
class ToSaveSimul:
    HLC: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    CDT: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    indoor_temperature: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    indoor_U: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    solicitation: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    solicitation_field_names: List[str] = field(default_factory=list)  # noqa: UP006
    Hb: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    Hb_labels: List[str] = field(default_factory=list)  # noqa: UP006


def create_mock_package():
    """Register a mock package so pickle can resolve thermal_dynamics_sim.*"""
    main_module = ModuleType("thermal_dynamics_sim")
    main_module.__package__ = "thermal_dynamics_sim"
    main_module.__path__ = []
    main_module.ToSaveSimul = ToSaveSimul

    utils_module = ModuleType("thermal_dynamics_sim.utils")
    utils_module.__package__ = "thermal_dynamics_sim.utils"
    utils_module.__path__ = []
    utils_module.ToSaveSimul = ToSaveSimul

    data_to_save_module = ModuleType("thermal_dynamics_sim.utils.data_to_save")
    data_to_save_module.__package__ = "thermal_dynamics_sim.utils"
    data_to_save_module.ToSaveSimul = ToSaveSimul

    sys.modules["thermal_dynamics_sim"] = main_module
    sys.modules["thermal_dynamics_sim.utils"] = utils_module
    sys.modules["thermal_dynamics_sim.utils.data_to_save"] = data_to_save_module

    main_module.utils = utils_module
    utils_module.data_to_save = data_to_save_module

    return main_module, utils_module, data_to_save_module


create_mock_package()


def combine_batches(batches: List[ToSaveSimul]) -> ToSaveSimul:  # noqa: UP006
    """Combine multiple ToSaveSimul batches into a single object."""
    if not batches:
        return ToSaveSimul()

    combined = ToSaveSimul()
    combined.indoor_temperature = torch.cat([b.indoor_temperature for b in batches], dim=0)
    combined.indoor_U = torch.cat([b.indoor_U for b in batches], dim=0)
    combined.HLC = torch.cat([b.HLC for b in batches], dim=0)
    combined.Hb = torch.cat([b.Hb for b in batches], dim=0)
    combined.CDT = torch.cat([b.CDT for b in batches], dim=0)
    combined.solicitation = torch.cat([b.solicitation for b in batches], dim=0)
    combined.Hb_labels = batches[0].Hb_labels
    combined.solicitation_field_names = batches[0].solicitation_field_names
    return combined


def load_single_batch(file_path: Union[str, Path]) -> ToSaveSimul:  # noqa: UP007
    """Load a single batch file containing simulation data."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    try:
        data = torch.load(file_path, weights_only=False)
        if not isinstance(data, ToSaveSimul):
            raise ValueError(f"Expected ToSaveSimul object, got {type(data)}")
        return data
    except Exception as e:
        raise RuntimeError(f"Failed to load {file_path}: {e}") from e


def load_simulation_data(folder_path: Path) -> ToSaveSimul:
    """Load all batch_*.pt files from a folder and combine them."""
    folder_path = Path(folder_path)
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    batch_files = sorted(glob.glob(str(folder_path / "batch_*.pt")))
    if not batch_files:
        raise FileNotFoundError(f"No batch_*.pt files found in {folder_path}")
    return combine_batches([load_single_batch(f) for f in batch_files])
