"""Extended Attention Mechanism (EAM) from 舒志强 EA-CMML paper."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertConfig


class EAMSelfAttention(nn.Module):
    """BERT-style self-attention with 1x1 conv refinement on attention maps."""

    def __init__(self, config: BertConfig, expansion_ratio: int = 4):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(config, 'embedding_size'):
            raise ValueError(
                f'The hidden size ({config.hidden_size}) is not a multiple of the number of attention '
                f'heads ({config.num_attention_heads})'
            )

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.expand_conv = nn.Conv2d(
            in_channels=self.num_attention_heads,
            out_channels=self.num_attention_heads * expansion_ratio,
            kernel_size=1,
        )
        self.activation = nn.GELU()
        self.reduce_conv = nn.Conv2d(
            in_channels=self.num_attention_heads * expansion_ratio,
            out_channels=self.num_attention_heads,
            kernel_size=1,
        )
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        past_key_values=None,
        position_ids=None,
        output_attentions=False,
    ):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask

        attn_probs = F.softmax(attention_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        attn_ex = self.activation(self.expand_conv(attn_probs))
        attn_mix = self.reduce_conv(attn_ex)
        attn_final = attn_probs + self.alpha * attn_mix

        context_layer = torch.matmul(attn_final, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        outputs = (context_layer, attn_final) if output_attentions else (context_layer, None)
        return outputs


class EAMMultiheadAttention(nn.Module):
    """Drop-in MHA (batch_first) with EAM on attention probability maps."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        expansion_ratio: int = 4,
        batch_first: bool = True,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f'embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.batch_first = batch_first

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.expand_conv = nn.Conv2d(num_heads, num_heads * expansion_ratio, kernel_size=1)
        self.activation = nn.GELU()
        self.reduce_conv = nn.Conv2d(num_heads * expansion_ratio, num_heads, kernel_size=1)
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None, need_weights=False):
        if not self.batch_first:
            raise NotImplementedError('EAMMultiheadAttention only supports batch_first=True')

        batch_size, tgt_len, _ = query.shape
        src_len = key.shape[1]

        q = self.q_proj(query).view(batch_size, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, src_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            scores = scores + attn_mask
        attn_probs = F.softmax(scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        attn_ex = self.activation(self.expand_conv(attn_probs))
        attn_mix = self.reduce_conv(attn_ex)
        attn_final = attn_probs + self.alpha * attn_mix

        context = torch.matmul(attn_final, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, tgt_len, self.embed_dim)
        output = self.proj_dropout(self.out_proj(context))
        weights = attn_final if need_weights else None
        return output, weights


class EAMTransformerEncoderLayer(nn.Module):
    """Transformer encoder layer whose self-attention uses EAM."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        expansion_ratio: int = 4,
    ):
        super().__init__()
        self.self_attn = EAMMultiheadAttention(
            d_model, nhead, dropout=dropout, expansion_ratio=expansion_ratio, batch_first=True,
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=None):
        del src_mask, is_causal
        src2, _ = self.self_attn(src, src, src, key_padding_mask=src_key_padding_mask)
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout2(src2))
        return src


def make_multihead_attention(
    embed_dim: int,
    num_heads: int,
    dropout: float,
    use_eam: bool,
    expansion_ratio: int = 4,
):
    if use_eam:
        return EAMMultiheadAttention(
            embed_dim, num_heads, dropout=dropout, expansion_ratio=expansion_ratio, batch_first=True,
        )
    return nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
