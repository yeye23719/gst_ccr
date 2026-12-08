import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_utils import WEIGHTS_NAME
from transformers.models.clip.modeling_clip import clip_loss
from transformers.utils import logging

from crmm.models.c3_ops import C3Helper
from crmm.models.clncp_config import CLNCPConfig
from crmm.models.feature_extractor_factory import FeatureExtractorFactory
from crmm.models.layer_utils import create_classifier, hf_loss_func
from crmm.cl_tab_text_probe import TabTextProbe, load_tab_text_probe
from crmm.contrastive_proj import ContrastiveMLPProjector, JEPATextPredictor

logger = logging.get_logger('transformers')

# the proposed CLNCP: Contrastive Language–Numeric-Category Pretraining
# TODO  change to CLNC-MTL: Contrastive Language–Numeric-Category multitask learning
# TODO  change to CNCT-MTL Contrastive Numeric-Category-Text multitask learning

TASK_MODE_DICT = {
    'pretrain': 'contrastive',
    'pair_match_evaluation': 'contrastive_evaluation',
    'finetune_classification': 'classification',
    'finetune_classification_scratch': 'classification',
    'finetune_classification_evaluation': 'classification',
    'multi_task_classification': 'contrastive_and_classification',
}


# @@@ try 1: stacking
# TODO, calc Correlation coefficient with extracted feature?
class StackingEnsembleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(4, 32)
        self.layer2 = nn.Linear(32, 2)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, logits1, logits2, labels):
        x = torch.cat([torch.sigmoid(logits1), torch.sigmoid(logits2)], dim=-1)
        # x = F.gelu(self.layer1(x))
        x = self.layer1(x)
        x = self.layer2(x)
        loss = self.loss_fn(x, labels)
        return loss, x


# @@@ try 2: weighted avg
class WeightedAvgEnsembleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.ones(1))
        self.w2 = nn.Parameter(torch.ones(1))
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, logits1, logits2, labels):
        combined_logits = torch.sigmoid(self.w1)* logits1 + torch.sigmoid(self.w2)*logits2
        loss = self.loss_fn(combined_logits, labels)
        return loss, combined_logits


class CLNCPPreTrainedModel(PreTrainedModel):
    config_class = CLNCPConfig
    base_model_prefix = "clncp"

    def save_pretrained(self, save_directory, **kwargs):
        # num/cat/joint share NumCatLanguageModel weights; HF save_pretrained rejects duplicates
        os.makedirs(save_directory, exist_ok=True)
        self.config.save_pretrained(save_directory)
        torch.save(self.state_dict(), os.path.join(save_directory, WEIGHTS_NAME))


class CLNCP(CLNCPPreTrainedModel):
    config_class = CLNCPConfig

    def __init__(self, config: CLNCPConfig):
        super().__init__(config)
        self.config = config
        self.use_modality = self.config.use_modality  # indicate which modalities involved
        self.fuse_modality = self.config.fuse_modality  # can be num, cat, num&cat
        self.n_modality = len(self.use_modality)
        self.n_labels = self.config.n_labels
        self.mode = self.config.mode

        self.contrastive_targets = set(self.config.contrastive_targets) \
            if self.config.contrastive_targets is not None else None
        _extractors = FeatureExtractorFactory(clncp_config=self.config).auto_create_all()
        self.feature_extractors = nn.ModuleDict({k: v for k, v in _extractors.items() if v is not None})
        self.contrastive_align = getattr(self.config, 'contrastive_align', 'tab_up') or 'tab_up'
        self.contrastive_proj_type = getattr(self.config, 'contrastive_proj_type', 'linear') or 'linear'
        self.jepa_pred_weight = float(getattr(self.config, 'jepa_pred_weight', 0.0) or 0.0)
        self.jepa_pred_mode = getattr(self.config, 'jepa_pred_mode', 'proj') or 'proj'
        self.cl_g_weight = float(getattr(self.config, 'cl_g_weight', 0.0) or 0.0)
        self.cl_g_loss_type = getattr(self.config, 'cl_g_loss_type', 'mse_probe_g') or 'mse_probe_g'
        self.projection_layer, self.text_projection_layer = self._create_contrastive_projections()
        self.classifier = self.get_classifier()
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))  # value copied from configuration_clip.py
        self.stop_contrastive = False

        if self.config.clncp_ensemble_method == 'weighted_avg':
            self.ensemble_model = WeightedAvgEnsembleModel()
        elif self.config.clncp_ensemble_method == 'stacking':
            self.ensemble_model = StackingEnsembleModel()
        elif self.config.clncp_ensemble_method == 'no_ensemble':
            self.ensemble_model = None
        elif self.config.clncp_ensemble_method == 'only_nll_pair_match':
            self.ensemble_model = None
        else:
            raise ValueError('clncp_ensemble_method not specified')

        joint_fe = self.feature_extractors['joint'] if 'joint' in self.feature_extractors else None
        text_fe = self.feature_extractors['text'] if 'text' in self.feature_extractors else None
        joint_dim = joint_fe.get_output_dim() if joint_fe is not None else 0
        text_raw_dim = text_fe.get_output_dim() if text_fe is not None else 0
        cts_dim = joint_dim if self.contrastive_align == 'text_down' else text_raw_dim
        self.c3 = C3Helper(
            tab_dim=joint_dim,
            text_dim=cts_dim,
            c3_mode=getattr(self.config, 'c3_mode', 'off'),
            corrupt_std=getattr(self.config, 'c3_corrupt_std', 0.05),
            cls_mode=getattr(self.config, 'c3_cls_mode', 'off'),
            cls_corrupt_std=getattr(self.config, 'c3_cls_corrupt_std', 0.05),
            cls_collapse=getattr(self.config, 'c3_cls_collapse', True),
        )
        self.cl_text_target = getattr(self.config, 'cl_text_target', 'full') or 'full'
        probe_label_mode = getattr(self.config, 'cl_probe_label_mode', 'none') or 'none'
        probe_hidden = int(getattr(self.config, 'cl_probe_mlp_hidden', 128) or 128)
        self.tab_text_probe = TabTextProbe(
            tab_dim=joint_dim,
            text_dim=cts_dim,
            probe_label_mode=probe_label_mode,
            mlp_hidden=probe_hidden,
        ) if joint_dim > 0 and cts_dim > 0 else None

        jepa_hidden = int(getattr(self.config, 'jepa_pred_hidden', 256) or 256)
        jepa_mode = getattr(self.config, 'jepa_pred_mode', 'proj') or 'proj'
        if (
            self.jepa_pred_weight > 0
            and jepa_mode == 'head'
            and joint_dim > 0
            and text_raw_dim > 0
        ):
            self.jepa_predictor = JEPATextPredictor(joint_dim, text_raw_dim, hidden_dim=jepa_hidden)
        else:
            self.jepa_predictor = None

        self.post_init()

    def _classification_feature_key(self):
        """Grouped S1-N uses fuse_modality=['num'] but cls/contrastive read pooled joint, not (B, F, D) num tokens."""
        if len(self.fuse_modality) == 2:
            return 'joint'
        if len(self.fuse_modality) == 1:
            if (
                getattr(self.config, 'joint_attention_type', 'bert') in ('grouped', 'mlp')
                and 'joint' in self.feature_extractors
            ):
                return 'joint'
            return self.fuse_modality[0]
        raise ValueError('Unrecognized fuse_modality')

    def get_classifier(self):
        classifier = None
        if self.mode not in ['contrastive', 'contrastive_evaluation']:
            key = self._classification_feature_key()
            classifier = create_classifier(
                input_dim=self.feature_extractors[key].get_output_dim(),
                n_class=self.n_labels,
            )
        return classifier

    def _create_contrastive_projections(self):
        """tab_up: Linear/MLP(joint->768). text_down: Linear/MLP(text->joint_dim)."""
        tab_proj, text_proj = None, None
        if self.mode not in ['contrastive', 'contrastive_evaluation', 'contrastive_and_classification']:
            return tab_proj, text_proj
        text_dim = self.feature_extractors['text'].get_output_dim()
        joint_dim = self.feature_extractors['joint'].get_output_dim()
        proj_hidden = int(getattr(self.config, 'contrastive_proj_hidden', 512) or 512)
        use_mlp = self.contrastive_proj_type == 'mlp'
        if self.contrastive_align == 'text_down':
            if text_dim != joint_dim:
                if use_mlp:
                    text_proj = ContrastiveMLPProjector(text_dim, joint_dim, hidden_dim=proj_hidden)
                else:
                    text_proj = nn.Linear(text_dim, joint_dim, bias=False)
        elif text_dim != joint_dim:
            if use_mlp:
                tab_proj = ContrastiveMLPProjector(joint_dim, text_dim, hidden_dim=proj_hidden)
            else:
                tab_proj = nn.Linear(joint_dim, text_dim, bias=False)
        return tab_proj, text_proj

    def get_projection_layer(self):
        return self.projection_layer

    def _project_text_for_contrastive(self, z_text: torch.Tensor) -> torch.Tensor:
        if self.text_projection_layer is not None:
            return self.text_projection_layer(z_text)
        return z_text

    def modality_features_step(self, inputs):
        modality_features = {'num': None, 'cat': None, 'text': None, 'joint': None, }

        def update_modality_features(modalities):
            for m in modalities:
                if m != 'joint' and modality_features[m] is None:
                    modality_features[m] = self.feature_extractors[m](inputs[m])

        def _joint_input_modalities():
            if isinstance(self.fuse_modality, list) and len(self.fuse_modality) > 1:
                return [m for m in self.fuse_modality if m in self.feature_extractors]
            jt = getattr(self.config, 'joint_attention_type', 'bert')
            if jt in ('grouped', 'mlp'):
                mods = ['num']
                if getattr(self.config, 'grouped_use_cat', True) and 'cat' in self.feature_extractors:
                    mods.append('cat')
                return mods
            return []

        def update_joint_feature():
            if modality_features['joint'] is not None:
                return
            if 'joint' not in self.feature_extractors:
                return
            joint_mods = _joint_input_modalities()
            if not joint_mods:
                return
            modality_features['joint'] = self.feature_extractors['joint'](
                {m: modality_features[m] for m in joint_mods}
            )

        if self.mode in ['contrastive', 'contrastive_evaluation', 'contrastive_and_classification']:
            update_modality_features(self.contrastive_targets)
            if 'joint' in self.contrastive_targets:
                update_modality_features(_joint_input_modalities() or ['num', 'cat'])
                update_joint_feature()

        if self.mode in ['classification', 'contrastive_and_classification']:
            update_modality_features(self.use_modality)
            update_joint_feature()

        return modality_features

    def _project_tab_for_contrastive(self, z_tab: torch.Tensor) -> torch.Tensor:
        if self.projection_layer is not None:
            return self.projection_layer(z_tab)
        return z_tab

    def _compute_decomposed_g_loss(
        self,
        z_tab_raw: torch.Tensor,
        z_tab_proj: torch.Tensor,
        z_text_raw: torch.Tensor,
        z_tab_cts: torch.Tensor,
        labels: torch.Tensor | None,
        sector_id,
        agency_id,
    ) -> torch.Tensor:
        probe = self.tab_text_probe
        if probe is None or not probe.ready or self.cl_g_weight <= 0:
            return torch.tensor(0.0, device=z_tab_raw.device)

        loss_type = self.cl_g_loss_type
        if loss_type in ('mse_probe_g', 'cosine_probe_g'):
            g_tgt = probe.compute_g(z_tab_raw, labels).detach()
            if loss_type == 'mse_probe_g':
                return F.mse_loss(z_tab_proj, g_tgt) * self.cl_g_weight
            g_pred = normalize_features(z_tab_proj)
            g_tgt_n = normalize_features(g_tgt)
            return (1 - F.cosine_similarity(g_pred, g_tgt_n, dim=-1)).mean() * self.cl_g_weight

        if loss_type == 'cl_ridge_residual':
            z_g_text_in = probe.compute_ridge_residual(z_text_raw, z_tab_raw)
            if self.contrastive_align == 'text_down':
                z_g_text_in = self._project_text_for_contrastive(z_g_text_in)
            z_g_text_cts = self.c3.apply_contrastive_text(
                z_g_text_in, labels,
                z_tab=z_tab_raw, sector_id=sector_id, agency_id=agency_id,
            )
            g_cl_loss, _ = self.contrastive_step(z_tab_cts, z_g_text_cts)
            return g_cl_loss * self.cl_g_weight

        raise ValueError(f'Unknown cl_g_loss_type: {loss_type}')

    def forward(self, return_loss=True, **inputs):
        modality_features = self.modality_features_step(inputs)
        m1_features_for_nll = None
        jepa_loss = torch.tensor(0.0, device=next(self.parameters()).device)

        if self.mode in ['contrastive', 'contrastive_evaluation', 'contrastive_and_classification']:
            contrastive_targets = list(self.contrastive_targets)
            m1 = contrastive_targets[1] if contrastive_targets[0] == 'text' else contrastive_targets[0]
            z_tab_raw = modality_features[m1]
            z_text_raw = modality_features['text']
            if self.jepa_pred_weight > 0 and self.training and return_loss:
                jepa_mode = getattr(self.config, 'jepa_pred_mode', 'proj') or 'proj'
                if jepa_mode == 'proj':
                    if self.contrastive_align == 'text_down':
                        jepa_pred = z_tab_raw
                        jepa_target = self._project_text_for_contrastive(z_text_raw).detach()
                    else:
                        jepa_pred = self._project_tab_for_contrastive(z_tab_raw)
                        jepa_target = z_text_raw.detach()
                    jepa_loss = F.mse_loss(jepa_pred, jepa_target) * self.jepa_pred_weight
                elif self.jepa_predictor is not None:
                    jepa_pred = self.jepa_predictor(z_tab_raw)
                    jepa_loss = F.mse_loss(jepa_pred, z_text_raw.detach()) * self.jepa_pred_weight
            if self.contrastive_align == 'text_down':
                z_tab_cts_in = z_tab_raw
                z_text_cts_in = self._project_text_for_contrastive(z_text_raw)
            else:
                z_tab_cts_in = self._project_tab_for_contrastive(z_tab_raw)
                z_text_cts_in = z_text_raw
            labels = inputs.get('labels')
            if self.tab_text_probe is not None and self.cl_text_target != 'full':
                z_text_cts_in = self.tab_text_probe.apply_cl_text_target(
                    z_text_cts_in, z_tab_raw, self.cl_text_target, labels=labels,
                )
            sector_id = inputs.get('sector_id')
            agency_id = inputs.get('agency_id')
            z_tab_cts = self.c3.apply_contrastive_tab_proj(
                z_tab_cts_in, labels,
                sector_id=sector_id, agency_id=agency_id, z_tab=z_tab_raw,
            )
            z_text_cts = self.c3.apply_contrastive_text(
                z_text_cts_in, labels,
                z_tab=z_tab_raw, sector_id=sector_id, agency_id=agency_id,
            )
            cts_loss, cts_logits = self.contrastive_step(z_tab_cts, z_text_cts)
            g_loss = torch.tensor(0.0, device=z_tab_raw.device)
            if self.training and return_loss:
                g_loss = self._compute_decomposed_g_loss(
                    z_tab_raw, z_tab_cts_in, z_text_raw, z_tab_cts, labels, sector_id, agency_id,
                )
            m1_features_for_nll = z_tab_cts

        if self.mode in ['classification', 'contrastive_and_classification']:
            cls_key = self._classification_feature_key()
            if cls_key == 'joint':
                extracted_features = self.c3.apply_classification(
                    modality_features['joint'],
                    inputs.get('labels'),
                    sector_id=inputs.get('sector_id'),
                    agency_id=inputs.get('agency_id'),
                )
            else:
                extracted_features = modality_features[cls_key]
            cls_loss, cls_logits, _ = hf_loss_func(extracted_features, self.classifier, inputs['labels'], self.n_labels)

        if self.mode in ['contrastive', 'contrastive_evaluation']:
            return cts_loss + jepa_loss + g_loss, cts_logits
        elif self.mode == 'classification':
            return cls_loss, cls_logits
        elif self.mode == 'contrastive_and_classification':
            nll_features = self.feature_extractors['text'](inputs['nll'])
            if self.contrastive_align == 'text_down':
                nll_features = self._project_text_for_contrastive(nll_features)
            _, nll_cts_logits = self.contrastive_step(
                m1_features_for_nll, nll_features, calc_loss=False
            )

            # @@@ try 1.1:
            # cls_probs = torch.softmax(cls_logits, dim=1)
            # nll_cts_probs = torch.softmax(nll_cts_logits, dim=1)
            # expert_guide_loss = mse_loss(cls_probs, nll_cts_probs)

            # @@@ try 1.2:
            # # 使用 torch.max 获取两个 tensor 每个位置的最大值
            # ensemble_logits, _ = torch.max(torch.stack((cls_logits, nll_cts_logits)), dim=0)

            if self.ensemble_model is not None:
                ensemble_loss, ensemble_logits = self.ensemble_model(cls_logits, nll_cts_logits, inputs['labels'])
                return cts_loss + cls_loss + ensemble_loss + jepa_loss + g_loss, ensemble_logits
                # return cts_loss + ensemble_loss, ensemble_logits
            elif self.config.clncp_ensemble_method == 'no_ensemble':
                return cts_loss + cls_loss + jepa_loss + g_loss, cls_logits
            elif self.config.clncp_ensemble_method == 'only_nll_pair_match':
                return cts_loss + jepa_loss + g_loss, nll_cts_logits

    def contrastive_step(self, m1_features, m2_features, calc_loss=True):
        m1_features = normalize_features(m1_features)
        m2_features = normalize_features(m2_features)
        logit_scale = self.logit_scale.exp()
        logits_per_m1 = torch.matmul(m1_features, m2_features.t()) * logit_scale
        logits_per_m2 = logits_per_m1.t()
        loss = clip_loss(logits_per_m2) if self.mode != 'contrastive_evaluation' and calc_loss else torch.tensor(0.)
        logits = logits_per_m1.softmax(dim=1)
        return loss, logits


def normalize_features(features):
    return features / features.norm(p=2, dim=-1, keepdim=True)


def load_clncp_from_dir(model_dir: str, config: CLNCPConfig | None = None) -> 'CLNCP':
    """Load CLNCP from a local checkpoint dir (supports pytorch_model.bin on torch<2.6)."""
    model_dir = os.path.abspath(model_dir)
    if config is None:
        config = CLNCPConfig.from_pretrained(model_dir)
    weights_bin = os.path.join(model_dir, WEIGHTS_NAME)
    if os.path.isfile(weights_bin):
        model = CLNCP(config)
        state = torch.load(weights_bin, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=False)
        return model
    return CLNCP.from_pretrained(model_dir, config=config)
