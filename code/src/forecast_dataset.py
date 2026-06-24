from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset


REQUIRED_KEYS = ("x_scaled", "x_unscaled", "y_scaled", "y_raw", "y_observed_mask")


class ForecastWindowDataset(Dataset):
    def __init__(self, npz_path: str | Path, horizon: int, input_length: int = 90, num_features: int = 14):
        self.npz_path = Path(npz_path)
        self.horizon = int(horizon)
        self.input_length = int(input_length)
        self.num_features = int(num_features)
        if not self.npz_path.exists():
            raise FileNotFoundError(self.npz_path)
        with np.load(self.npz_path) as data:
            missing = [k for k in REQUIRED_KEYS if k not in data.files]
            if missing:
                raise ValueError(f"Missing NPZ arrays: {missing}")
            self.arrays: Dict[str, np.ndarray] = {k: data[k].copy() for k in REQUIRED_KEYS}
        self._validate()

    def _validate(self) -> None:
        x_scaled = self.arrays["x_scaled"]
        x_unscaled = self.arrays["x_unscaled"]
        y_scaled = self.arrays["y_scaled"]
        y_raw = self.arrays["y_raw"]
        mask = self.arrays["y_observed_mask"]
        n = x_scaled.shape[0]
        if x_scaled.dtype != np.float32 or x_unscaled.dtype != np.float32:
            raise ValueError("x arrays must be float32")
        if y_scaled.dtype != np.float32 or y_raw.dtype != np.float32:
            raise ValueError("y arrays must be float32")
        if mask.dtype not in (np.uint8, np.bool_):
            raise ValueError("mask must be uint8 or bool")
        if x_scaled.shape != (n, self.input_length, self.num_features):
            raise ValueError(f"Bad x_scaled shape: {x_scaled.shape}")
        if x_unscaled.shape != x_scaled.shape:
            raise ValueError(f"Bad x_unscaled shape: {x_unscaled.shape}")
        if y_scaled.shape != (n, self.horizon) or y_raw.shape != (n, self.horizon):
            raise ValueError("Bad y shape")
        if mask.shape != (n, self.horizon):
            raise ValueError("Bad mask shape")
        for name, arr in self.arrays.items():
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in {name}")

    def __len__(self) -> int:
        return int(self.arrays["x_scaled"].shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "x_scaled": torch.from_numpy(self.arrays["x_scaled"][idx].copy()),
            "y_scaled": torch.from_numpy(self.arrays["y_scaled"][idx].copy()),
            "y_raw": torch.from_numpy(self.arrays["y_raw"][idx].copy()),
            "y_observed_mask": torch.from_numpy(self.arrays["y_observed_mask"][idx].astype(np.bool_).copy()),
        }
