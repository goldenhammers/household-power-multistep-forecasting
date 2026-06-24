from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class CausalTCNBlock(nn.Module):
    def __init__(self, d_model: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = x.transpose(1, 2)
        y = F.pad(y, (self.left_padding, 0))
        y = self.conv(y).transpose(1, 2)
        y = self.dropout(self.activation(y))
        return self.norm(residual + y)


class DecompTCNTransformerDirect(nn.Module):
    model_type = "decomp_tcn_transformer_direct"

    def __init__(
        self,
        feature_order: list[str],
        input_dim: int = 14,
        seq_len: int = 90,
        d_model: int = 64,
        nhead: int = 4,
        transformer_num_layers: int = 2,
        dim_feedforward: int = 128,
        tcn_kernel_size: int = 3,
        tcn_dilations: list[int] | tuple[int, ...] = (1, 2, 4),
        moving_average_window: int = 7,
        dropout: float = 0.1,
        horizon: int = 90,
        target_feature_name: str = "global_active_power_daily_sum",
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if target_feature_name not in feature_order:
            raise ValueError(f"target feature {target_feature_name!r} not found in feature_order")
        if input_dim != len(feature_order):
            raise ValueError("input_dim must equal len(feature_order)")
        if moving_average_window <= 0:
            raise ValueError("moving_average_window must be positive")
        self.feature_order = list(feature_order)
        self.active_power_index = self.feature_order.index(target_feature_name)
        self.input_dim = int(input_dim)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.moving_average_window = int(moving_average_window)

        self.shared_projection = nn.Linear(input_dim, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        self.trend_projection = nn.Linear(1, d_model)
        self.residual_projection = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.trend_encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_num_layers)
        self.local_tcn = nn.ModuleList([
            CausalTCNBlock(d_model=d_model, kernel_size=tcn_kernel_size, dilation=int(d), dropout=dropout)
            for d in tcn_dilations
        ])
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.head = nn.Linear(d_model, horizon)
        self.last_gate: torch.Tensor | None = None

    def causal_moving_average(self, series: torch.Tensor) -> torch.Tensor:
        if series.ndim != 2:
            raise ValueError("series must have shape [B, T]")
        left = self.moving_average_window - 1
        padded = F.pad(series.unsqueeze(1), (left, 0), mode="replicate")
        trend = F.avg_pool1d(padded, kernel_size=self.moving_average_window, stride=1)
        return trend.squeeze(1)

    def local_branch_tokens(self, residual_tokens: torch.Tensor) -> torch.Tensor:
        x = residual_tokens
        for block in self.local_tcn:
            x = block(x)
        return x

    def compute_gate(self, h_trend: torch.Tensor, h_local: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate_mlp(torch.cat([h_trend, h_local], dim=-1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [B,T,F], got {tuple(x.shape)}")
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"Expected input_dim={self.input_dim}, got {x.shape[-1]}")
        if x.shape[1] > self.seq_len:
            raise ValueError(f"Sequence length {x.shape[1]} exceeds seq_len={self.seq_len}")
        shared = self.shared_projection(x) + self.position_embedding[:, : x.shape[1], :]
        active = x[:, :, self.active_power_index]
        trend = self.causal_moving_average(active)
        residual = active - trend

        trend_tokens = shared + self.trend_projection(trend.unsqueeze(-1))
        residual_tokens = shared + self.residual_projection(residual.unsqueeze(-1))
        h_trend = self.trend_encoder(trend_tokens)[:, -1, :]
        h_local = self.local_branch_tokens(residual_tokens)[:, -1, :]
        gate = self.compute_gate(h_trend, h_local)
        self.last_gate = gate.detach()
        fused = gate * h_trend + (1.0 - gate) * h_local
        out = self.head(fused)
        if out.shape[-1] != self.horizon:
            raise RuntimeError("bad output horizon")
        if not torch.isfinite(out).all():
            raise RuntimeError("model produced non-finite output")
        return out
