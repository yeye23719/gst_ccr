from transformers import PretrainedConfig


class CLNCPConfig(PretrainedConfig):

    def __init__(self,
                 n_labels=0,
                 num_feat_dim=0,
                 use_modality=None,
                 fuse_modality=None,
                 modality_fusion_method=None,
                 max_text_length=None,
                 language_model_cache_dir=None,
                 language_model_name=None,
                 language_model_local_files_only=None,
                 load_hf_pretrained=True,
                 freeze_language_model_params=False,
                 mode=None,
                 contrastive_targets=None,
                 cat_vocab_size=None,
                 clncp_ensemble_method=None,
                 num_cat_language_model_hyperparameters=None,
                 dataset_name=None,
                 joint_attention_type='bert',
                 grouped_num_layers=4,
                 grouped_cat_encoder_layers=2,
                 grouped_num_heads=8,
                 grouped_dropout=0.1,
                 grouped_use_cat=True,
                 grouped_num_global_layers=0,
                 grouped_fusion_type='concat',
                 grouped_pool_only=False,
                 use_eam=False,
                 eam_expansion_ratio=4,
                 c3_mode='off',
                 c3_corrupt_std=0.05,
                 c3_cls_mode='off',
                 c3_cls_corrupt_std=0.05,
                 c3_cls_collapse=True,
                 contrastive_align='tab_up',
                 cl_text_target='full',
                 cl_probe_label_mode='none',
                 cl_probe_mlp_hidden=128,
                 contrastive_proj_type='linear',
                 contrastive_proj_hidden=512,
                 jepa_pred_weight=0.0,
                 jepa_pred_mode='proj',
                 jepa_pred_hidden=256,
                 cl_g_weight=0.0,
                 cl_g_loss_type='mse_probe_g',
                 **kwargs):
        super().__init__(**kwargs)
        # unique label count
        self.n_labels = n_labels
        # numerical feature dimension after num_transformer in dataset.crmm_data.MultimodalData.transform_features
        self.num_feat_dim = num_feat_dim
        self.use_modality = use_modality
        self.fuse_modality = fuse_modality
        self.modality_fusion_method = modality_fusion_method
        self.max_text_length = max_text_length
        self.language_model_cache_dir = language_model_cache_dir
        self.language_model_name = language_model_name
        self.language_model_local_files_only = language_model_local_files_only
        self.load_hf_pretrained = load_hf_pretrained
        self.freeze_language_model_params = freeze_language_model_params
        self.mode = mode
        self.contrastive_targets = contrastive_targets
        self.cat_vocab_size = cat_vocab_size
        self.clncp_ensemble_method = clncp_ensemble_method
        self.num_cat_language_model_hyperparameters = num_cat_language_model_hyperparameters
        self.dataset_name = dataset_name
        self.joint_attention_type = joint_attention_type
        self.grouped_num_layers = grouped_num_layers
        self.grouped_cat_encoder_layers = grouped_cat_encoder_layers
        self.grouped_num_heads = grouped_num_heads
        self.grouped_dropout = grouped_dropout
        self.grouped_use_cat = grouped_use_cat
        self.grouped_num_global_layers = grouped_num_global_layers
        self.grouped_fusion_type = grouped_fusion_type
        self.grouped_pool_only = grouped_pool_only
        self.use_eam = use_eam
        self.eam_expansion_ratio = eam_expansion_ratio
        self.c3_mode = c3_mode
        self.c3_corrupt_std = c3_corrupt_std
        self.c3_cls_mode = c3_cls_mode
        self.c3_cls_corrupt_std = c3_cls_corrupt_std
        self.c3_cls_collapse = c3_cls_collapse
        self.contrastive_align = contrastive_align
        self.cl_text_target = cl_text_target
        self.cl_probe_label_mode = cl_probe_label_mode
        self.cl_probe_mlp_hidden = cl_probe_mlp_hidden
        self.contrastive_proj_type = contrastive_proj_type
        self.contrastive_proj_hidden = contrastive_proj_hidden
        self.jepa_pred_weight = jepa_pred_weight
        self.jepa_pred_mode = jepa_pred_mode
        self.jepa_pred_hidden = jepa_pred_hidden
        self.cl_g_weight = cl_g_weight
        self.cl_g_loss_type = cl_g_loss_type
