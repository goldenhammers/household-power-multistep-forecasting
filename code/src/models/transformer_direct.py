from __future__ import annotations

import torch
from torch import nn


class TransformerDirect(nn.Module):
    def __init__(
        self,
        input_dim: int = 14,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        horizon: int = 90,
        max_seq_len: int = 90,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if input_dim <= 0 or horizon <= 0 or max_seq_len <= 0:
            raise ValueError("input_dim, horizon, and max_seq_len must be positive")
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.max_seq_len = int(max_seq_len)
        self.input_projection = nn.Linear(self.input_dim, self.d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, self.max_seq_len, self.d_model))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(self.d_model, self.horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [batch, time, features], got {tuple(x.shape)}")
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"Expected input_dim={self.input_dim}, got {x.shape[-1]}")
        if x.shape[1] > self.max_seq_len:
            raise ValueError(f"Sequence length {x.shape[1]} exceeds max_seq_len={self.max_seq_len}")
        tokens = self.input_projection(x)
        tokens = tokens + self.position_embedding[:, : x.shape[1], :]
        encoded = self.encoder(tokens)
        out = self.head(encoded[:, -1, :])
        if out.shape[-1] != self.horizon:
            raise RuntimeError(f"Expected horizon={self.horizon}, got {out.shape[-1]}")
        if not torch.isfinite(out).all():
            raise RuntimeError("TransformerDirect produced NaN or Inf")
        return out
