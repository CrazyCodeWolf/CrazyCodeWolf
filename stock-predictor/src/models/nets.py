"""Neural network building blocks for sequential modelling."""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch import nn


class TemporalConvNet(nn.Module):
    """Temporal Convolutional Network with residual stacks."""

    def __init__(self, input_size: int, channels: List[int], kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        in_channels = input_size
        dilation = 1
        for out_channels in channels:
            padding = (kernel_size - 1) * dilation
            conv = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
            )
            layers.append(nn.utils.weight_norm(conv))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            layers.append(Chomp1d(padding))
            in_channels = out_channels
            dilation *= 2
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features)
        x = x.permute(0, 2, 1)  # to (batch, features, seq_len)
        out = self.network(x)
        out = out.permute(0, 2, 1)
        return out


class Chomp1d(nn.Module):
    """Trim padding added by causal convolution."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[..., :-self.chomp_size].contiguous()


class AttentionPooling(nn.Module):
    """Additive attention pooling for sequence embeddings."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.query = nn.Linear(input_dim, hidden_dim)
        self.key = nn.Linear(input_dim, hidden_dim)
        self.value = nn.Linear(input_dim, hidden_dim)
        self.scale = hidden_dim**0.5

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, seq_len, hidden_dim)
        q = self.query(x[:, -1, :]).unsqueeze(1)  # (batch, 1, hidden)
        k = self.key(x)
        v = self.value(x)
        attn_weights = torch.softmax((q @ k.transpose(1, 2)) / self.scale, dim=-1)
        context = attn_weights @ v
        context = context.squeeze(1)
        attn_weights = attn_weights.squeeze(1)
        return context, attn_weights


class LSTMEncoder(nn.Module):
    """LSTM encoder returning hidden embeddings."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return output


class MLP(nn.Module):
    """Simple multi-layer perceptron."""

    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int, dropout: float = 0.1, activation: str = "relu"):
        super().__init__()
        layers = []
        dims = [input_dim] + hidden_dims
        act_layer = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
        }.get(activation.lower(), nn.ReLU)
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(act_layer())
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-1], output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
