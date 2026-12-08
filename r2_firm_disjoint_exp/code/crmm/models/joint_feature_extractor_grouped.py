import torch.nn as nn

from crmm.dataset.data_info import NUM_FEATURE_GROUPS
from crmm.models.grouped_attention import (
    CatSideEncoder,
    CrossAttentionFusion,
    GroupedNumEncoder,
    JointFusion,
)


class GroupedJointFeatureExtractor(nn.Module):
    def __init__(
        self,
        dataset_name: str,
        hidden_dim: int,
        grouped_num_layers: int = 4,
        grouped_cat_encoder_layers: int = 2,
        grouped_num_heads: int = 8,
        grouped_dropout: float = 0.1,
        grouped_use_cat: bool = True,
        grouped_num_global_layers: int = 0,
        grouped_fusion_type: str = 'concat',
        grouped_pool_only: bool = False,
        use_eam: bool = False,
        eam_expansion_ratio: int = 4,
    ):
        super().__init__()
        if dataset_name not in NUM_FEATURE_GROUPS:
            raise ValueError(f'No NUM_FEATURE_GROUPS for dataset {dataset_name}')
        self.hidden_dim = hidden_dim
        self.grouped_use_cat = grouped_use_cat
        self.num_encoder = GroupedNumEncoder(
            NUM_FEATURE_GROUPS[dataset_name],
            hidden_dim,
            num_layers=grouped_num_layers,
            num_heads=grouped_num_heads,
            dropout=grouped_dropout,
            num_global_layers=grouped_num_global_layers,
            pool_only=grouped_pool_only,
            use_eam=use_eam,
            eam_expansion_ratio=eam_expansion_ratio,
        )
        self.cat_encoder = CatSideEncoder(
            hidden_dim,
            num_layers=grouped_cat_encoder_layers if grouped_use_cat else 0,
            num_heads=grouped_num_heads,
            dropout=grouped_dropout,
            use_eam=use_eam,
            eam_expansion_ratio=eam_expansion_ratio,
        ) if grouped_use_cat else None
        self.grouped_fusion_type = grouped_fusion_type
        if grouped_fusion_type == 'cross_attn' and grouped_use_cat:
            self.fusion = CrossAttentionFusion(
                hidden_dim,
                num_heads=grouped_num_heads,
                dropout=grouped_dropout,
                use_eam=use_eam,
                eam_expansion_ratio=eam_expansion_ratio,
            )
        else:
            self.fusion = JointFusion(hidden_dim, use_cat=grouped_use_cat)
        self.dropout = nn.Dropout(0.2)

    def forward(self, inputs):
        num_repr, _ = self.num_encoder(inputs['num'])
        num_repr = self.dropout(num_repr)
        if self.grouped_use_cat and 'cat' in inputs and inputs['cat'] is not None:
            if self.grouped_fusion_type == 'cross_attn':
                cat_seq = self.cat_encoder(inputs['cat'], return_sequence=True)
                cat_seq = self.dropout(cat_seq)
                return self.fusion(num_repr, cat_seq)
            cat_repr = self.cat_encoder(inputs['cat'])
            cat_repr = self.dropout(cat_repr)
            return self.fusion(num_repr, cat_repr)
        return self.fusion(num_repr)

    def get_output_dim(self):
        return self.hidden_dim
