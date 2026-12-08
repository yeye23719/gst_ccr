"""Contrastive MLP projector (Scheme A) and JEPA text predictor (Scheme B)."""
from __future__ import annotations

import torch
import torch.nn as nn


class ContrastiveMLPProjector(nn.Module):
    """SimCLR-style 2-layer MLP: tab joint dim -> text contrastive dim."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 512):
        super().__init__()
        h2 = max(hidden_dim // 2, 64)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, h2, bias=True),
            nn.GELU(),
            nn.Linear(h2, out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class JEPATextPredictor(nn.Module):
    """Predict frozen text embedding from tab joint (train only, target detached)."""

    def __init__(self, tab_dim: int, text_dim: int, hidden_dim: int = 256):
        super().__init__()
        h2 = max(hidden_dim // 2, 64)
        self.net = nn.Sequential(
            nn.Linear(tab_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, h2),
            nn.GELU(),
            nn.Linear(h2, text_dim),
        )

    def forward(self, z_tab: torch.Tensor) -> torch.Tensor:
        return self.net(z_tab)
