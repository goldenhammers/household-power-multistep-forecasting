from __future__ import annotations

import numpy as np
import torch


def _torch_mask(mask: torch.Tensor) -> torch.Tensor:
    m = mask.bool()
    if int(m.sum().item()) == 0:
        raise ValueError("mask has zero observed elements")
    return m


def masked_mse_torch(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = _torch_mask(mask)
    diff = pred[m] - target[m]
    return torch.mean(diff * diff)


def masked_mae_torch(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = _torch_mask(mask)
    return torch.mean(torch.abs(pred[m] - target[m]))


def _numpy_mask(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    if int(m.sum()) == 0:
        raise ValueError("mask has zero observed elements")
    return m


def masked_mse_numpy(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    m = _numpy_mask(mask)
    diff = pred[m] - target[m]
    return float(np.mean(diff * diff))


def masked_mae_numpy(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    m = _numpy_mask(mask)
    return float(np.mean(np.abs(pred[m] - target[m])))


def inverse_transform_target(values, mean: float, scale: float):
    return values * scale + mean


def observed_count(mask) -> int:
    return int(np.asarray(mask).astype(bool).sum())


def observed_ratio(mask) -> float:
    arr = np.asarray(mask)
    if arr.size == 0:
        raise ValueError("empty mask")
    return observed_count(arr) / float(arr.size)
