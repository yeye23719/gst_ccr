import torch
import torch.nn as nn

from crmm.models.eam_attention import EAMTransformerEncoderLayer, make_multihead_attention


def _valid_num_heads(embed_dim: int, max_heads: int, group_size: int) -> int:
    for h in range(min(max_heads, group_size, embed_dim), 0, -1):
        if embed_dim % h == 0:
            return h
    return 1


class GroupedBlock(nn.Module):
    """Intra-group attention + inter-group MHA/FFN; optional broadcast back to tokens."""

    def __init__(
        self,
        feature_groups,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        pool_only: bool = False,
        use_eam: bool = False,
        eam_expansion_ratio: int = 4,
    ):
        super().__init__()
        self.feature_groups = feature_groups
        self.hidden_dim = hidden_dim
        self.num_groups = len(feature_groups)
        self.pool_only = pool_only

        self.intra_attentions = nn.ModuleList()
        self.intra_single = nn.ModuleList()
        for group_indices in feature_groups:
            if len(group_indices) > 1:
                heads = _valid_num_heads(hidden_dim, num_heads, len(group_indices))
                self.intra_attentions.append(
                    make_multihead_attention(
                        hidden_dim, heads, dropout, use_eam, eam_expansion_ratio,
                    )
                )
                self.intra_single.append(None)
            else:
                self.intra_attentions.append(None)
                self.intra_single.append(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.LayerNorm(hidden_dim),
                    )
                )

        self.inter_attention = make_multihead_attention(
            hidden_dim, num_heads, dropout, use_eam, eam_expansion_ratio,
        )
        self.inter_norm1 = nn.LayerNorm(hidden_dim)
        self.inter_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.inter_norm2 = nn.LayerNorm(hidden_dim)

        merge_index = []
        for gi, group_indices in enumerate(feature_groups):
            merge_index.extend([gi] * len(group_indices))
        self.register_buffer('token_group_index', torch.tensor(merge_index, dtype=torch.long), persistent=False)

    def forward(self, h: torch.Tensor):
        """h: (B, D, H) -> h_out (B, D, H), group_tokens (B, G, H)"""
        batch_size, _, hidden_dim = h.shape
        group_outputs = []

        for gi, group_indices in enumerate(self.feature_groups):
            group_h = h[:, group_indices, :]
            if len(group_indices) > 1:
                attended, _ = self.intra_attentions[gi](group_h, group_h, group_h)
                group_outputs.append(attended.mean(dim=1))
            else:
                group_outputs.append(self.intra_single[gi](group_h.squeeze(1)))

        group_tokens = torch.stack(group_outputs, dim=1)
        residual = group_tokens
        group_tokens, _ = self.inter_attention(group_tokens, group_tokens, group_tokens)
        group_tokens = self.inter_norm1(group_tokens + residual)
        residual = group_tokens
        group_tokens = self.inter_ffn(group_tokens)
        group_tokens = self.inter_norm2(group_tokens + residual)

        if self.pool_only:
            return h, group_tokens
        group_by_token = group_tokens[:, self.token_group_index, :]
        h_out = self.inter_norm2(h + group_by_token)
        return h_out, group_tokens


class GroupedNumEncoder(nn.Module):
    def __init__(
        self,
        feature_groups,
        hidden_dim: int,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_global_layers: int = 0,
        pool_only: bool = False,
        use_eam: bool = False,
        eam_expansion_ratio: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pool_only = pool_only
        self.blocks = nn.ModuleList([
            GroupedBlock(
                feature_groups, hidden_dim, num_heads, dropout,
                pool_only=pool_only, use_eam=use_eam, eam_expansion_ratio=eam_expansion_ratio,
            )
            for _ in range(num_layers)
        ])
        self.num_global_layers = num_global_layers
        if num_global_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=False,
            )
            self.global_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_global_layers)
        else:
            self.global_encoder = None

    def forward(self, num_embeds: torch.Tensor) -> torch.Tensor:
        h = num_embeds
        last_group_tokens = None
        for block in self.blocks:
            h, last_group_tokens = block(h)
        if self.pool_only and last_group_tokens is not None:
            return last_group_tokens.mean(dim=1), last_group_tokens
        if self.global_encoder is not None:
            h = self.global_encoder(h)
        return h.mean(dim=1), last_group_tokens

    def get_output_dim(self):
        return self.hidden_dim


class CatSideEncoder(nn.Module):
    """Lightweight Transformer on categorical BPE embeddings only."""

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_eam: bool = False,
        eam_expansion_ratio: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        if num_layers > 0:
            if use_eam:
                self.encoder = nn.ModuleList([
                    EAMTransformerEncoderLayer(
                        hidden_dim, num_heads, hidden_dim * 4, dropout, eam_expansion_ratio,
                    )
                    for _ in range(num_layers)
                ])
            else:
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=num_heads,
                    dim_feedforward=hidden_dim * 4,
                    dropout=dropout,
                    activation='gelu',
                    batch_first=True,
                    norm_first=False,
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        else:
            self.encoder = None

    def forward(self, cat_embeds: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        if self.encoder is None:
            out = cat_embeds
        elif isinstance(self.encoder, nn.ModuleList):
            out = cat_embeds
            for layer in self.encoder:
                out = layer(out)
        else:
            out = self.encoder(cat_embeds)
        if return_sequence:
            return out
        return out.mean(dim=1)

    def get_output_dim(self):
        return self.hidden_dim


class JointFusion(nn.Module):
    def __init__(self, hidden_dim: int, use_cat: bool = True):
        super().__init__()
        self.use_cat = use_cat
        if use_cat:
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
        else:
            self.fusion = nn.Identity()

    def forward(self, num_repr: torch.Tensor, cat_repr: torch.Tensor = None) -> torch.Tensor:
        if not self.use_cat or cat_repr is None:
            return num_repr
        return self.fusion(torch.cat([num_repr, cat_repr], dim=-1))


class CrossAttentionFusion(nn.Module):
    """num summary attends to categorical token sequence."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_eam: bool = False,
        eam_expansion_ratio: int = 4,
    ):
        super().__init__()
        self.cross_attn = make_multihead_attention(
            hidden_dim, num_heads, dropout, use_eam, eam_expansion_ratio,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, num_repr: torch.Tensor, cat_seq: torch.Tensor) -> torch.Tensor:
        q = num_repr.unsqueeze(1)
        attn_out, _ = self.cross_attn(q, cat_seq, cat_seq)
        h = self.norm1(num_repr + attn_out.squeeze(1))
        return self.norm2(h + self.ffn(h))
