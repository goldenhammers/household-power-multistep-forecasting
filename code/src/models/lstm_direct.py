from __future__ import annotations

import torch
from torch import nn


class LSTMDirect(nn.Module):
    def __init__(self, input_size: int = 14, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.1, horizon: int = 90):
        super().__init__()
        self.horizon = int(horizon)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, self.horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [batch, time, features], got {tuple(x.shape)}")
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)
