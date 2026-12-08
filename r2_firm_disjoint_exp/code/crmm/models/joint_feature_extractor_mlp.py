"""Tabular joint encoder: mean-pool num/cat token embeddings → MLP (no attention)."""
import torch
import torch.nn as nn


def _pool_tokens(x: torch.Tensor) -> torch.Tensor:
    """(B, T, D) -> (B, D); (B, D) unchanged."""
    if x.dim() == 3:
        return x.mean(dim=1)
    if x.dim() == 2:
        return x
    raise ValueError(f'Expected 2D or 3D tensor, got shape {tuple(x.shape)}')


class MlpJointFeatureExtractor(nn.Module):
    """
    Fragile baseline: no Bert stack, no grouped MHA — only pooling + MLP on
    per-field embeddings from Num/Cat extractors.
    """

    def __init__(self, hidden_dim: int, use_cat: bool = True, dropout: float = 0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_cat = use_cat
        in_dim = hidden_dim * (2 if use_cat else 1)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, inputs):
        parts = []
        if 'num' in inputs and inputs['num'] is not None:
            parts.append(_pool_tokens(inputs['num']))
        if self.use_cat and 'cat' in inputs and inputs['cat'] is not None:
            parts.append(_pool_tokens(inputs['cat']))
        if not parts:
            raise ValueError('MlpJointFeatureExtractor requires num and/or cat embeddings')
        return self.mlp(torch.cat(parts, dim=-1))

    def get_output_dim(self):
        return self.hidden_dim
