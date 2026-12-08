import os
from dataclasses import dataclass, field
from typing import Optional, Union

from transformers import TrainingArguments, IntervalStrategy, SchedulerType

os.environ["WANDB_DISABLED"] = "true"
TASK = ['pretrain', 'fine_tune', 'fine_tune_from_scratch']
MODALITY = ['num', 'cat', 'text']


@dataclass
class CrmmTrainingArguments(TrainingArguments):
    # @@@@ 1. our args
    # report_to: str = field(default='wandb')·
    root_dir: str = field(default='./exps', metadata={"help": "parent dir of output_dir"})
    pretrained_model_dir: str = field(default=None, metadata={"help": ""})
    finetuned_model_dir: str = field(default=None, metadata={"help": "can be load for only evaluation"})
    auto_create_model_dir: bool = field(default=True, metadata={"help": "auto create model dir in root_dir"})
    fixed_output_dir: Optional[str] = field(
        default=None,
        metadata={"help": "If set, use this directory (creates output/ and logging/ subdirs) instead of timestamped path"},
    )
    save_excel_path: str = field(default='./excel/res.xlsx', metadata={"help": ""})
    save_hist_eval_csv_path: str = field(default=None, metadata={"help": ""})
    task: str = field(default=None, metadata={"help": "", })
    use_modality: str = field(default=None, metadata={"help": ""})
    fuse_modality: str = field(default=None, metadata={"help": ""})
    modality_fusion_method: str = field(default=None, metadata={"help": ""})
    contrastive_targets: str = field(default=None, metadata={"help": ""})
    contrastive_early_stopping_epoch: int = field(default=None, metadata={"help": ""})
    clncp_ensemble_method: str = field(default=None, metadata={"help": ""})
    patience: int = field(default=1000, metadata={"help": ""})

    # @@@@ 2. huggingface args
    # output_dir and logging_dir will be auto set in runner_setup.setup
    output_dir: str = field(default=None, metadata={
        "help": "The output directory where the model predictions and checkpoints will be written."}, )
    logging_dir: Optional[str] = field(default=None, metadata={"help": "Tensorboard log dir."})
    overwrite_output_dir: bool = field(default=True, metadata={
        "help": ("Overwrite the content of the output directory. "
                 "Use this to continue training if output_dir points to a checkpoint directory.")})
    do_train: bool = field(default=True, metadata={"help": "Whether to run training."})
    do_eval: bool = field(default=True, metadata={"help": "Whether to run eval on the dev set."})
    do_predict: bool = field(default=False, metadata={"help": "Whether to run predictions on the test set."})
    # remove_unused_columns should be False in our custom model!
    remove_unused_columns: Optional[bool] = field(
        default=False, metadata={"help": "Remove columns not required by the model when using an nlp.Dataset."}
    )
    num_train_epochs: float = field(default=100, metadata={"help": "Total number of training epochs to perform."})
    logging_steps: int = field(default=10, metadata={"help": "Log every X updates steps."})
    no_cuda: bool = field(default=False, metadata={"help": "Do not use CUDA even when it is available"})
    per_device_train_batch_size: int = field(default=200, metadata={
        "help": "Batch size per GPU/TPU core/CPU for training."})
    evaluation_strategy: Union[IntervalStrategy, str] = field(default=IntervalStrategy.EPOCH, metadata={
        "help": "The evaluation strategy to use."}, )  # metric will be checked in early-stopping
    dataloader_num_workers: int = field(default=16, metadata={
        "help": ("Number of subprocesses to use for data loading (PyTorch only). 0 means that the data will be loaded"
                 " in the main process.")})
    save_strategy: Union[IntervalStrategy, str] = field(default="epoch", metadata={
        "help": "The checkpoint save strategy to use."})
    load_best_model_at_end: Optional[bool] = field(default=True, metadata={
        "help": "Whether or not to load the best model found during training at the end of training."})
    save_total_limit: Optional[int] = field(default=1, metadata={
        "help": ("Limit the total amount of checkpoints. "
                 "Deletes the older checkpoints in the output_dir. Default is unlimited checkpoints")})
    auto_find_batch_size: bool = field(default=True, metadata={
        "help": ("Whether to automatically decrease the batch size in half and rerun the training loop again each time"
                 " a CUDA Out-of-Memory was reached")})
    weight_decay: float = field(default=0.0, metadata={"help": "Weight decay for AdamW if we apply some."})
    lr_scheduler_type: Union[SchedulerType, str] = field(
        default="linear",
        metadata={"help": "The scheduler type to use."},
    )
    fp16: bool = field(
        default=not no_cuda,
        metadata={"help": "Whether to use fp16 (mixed) precision instead of 32-bit"},
    )

    # PyTorch 2.0 specifics
    # bf16: bool = field(default=True, metadata={})
    # torch_compile: bool = field(default=False, metadata={})
    optim: str = field(
        default='adamw_torch_fused' if not no_cuda else 'adamw_torch',
        metadata={},
    )

    def __post_init__(self):
        # transformers>=4.x uses eval_strategy; keep evaluation_strategy CLI for older scripts.
        ev = getattr(self, 'evaluation_strategy', None)
        if ev is not None:
            object.__setattr__(self, 'eval_strategy', ev)
        super().__post_init__()
        if isinstance(self.use_modality, str):
            self.use_modality = [m.strip() for m in self.use_modality.split(',')]
        if isinstance(self.fuse_modality, str):
            self.fuse_modality = [m.strip() for m in self.fuse_modality.split(',')]
        if isinstance(self.contrastive_targets, str):
            if self.contrastive_targets == 'None':
                self.contrastive_targets = None
            else:
                self.contrastive_targets = [m.strip() for m in self.contrastive_targets.split(',')]

        if self.task == 'pretrain' or self.task == 'continue_pretrain':
            self.metric_for_best_model = 'loss'
            self.greater_is_better = False
            self.evaluation_strategy = 'no'
            self.eval_strategy = 'no'
        else:
            # # self.metric_for_best_model = 'loss'
            # # self.greater_is_better = False
            # # self.metric_for_best_model = 'acc'

            if self.metric_for_best_model is None:
                self.metric_for_best_model = 'acc'
            if self.greater_is_better is None:
                self.greater_is_better = True

            # Per-epoch val/test CSV is logged by EvaluateEveryNthEpoch; keep Trainer eval enabled.
            # (Previously evaluation_strategy was forced to 'no', which broke load_best_model_at_end.)

        if (
            not self.fixed_output_dir
            and self.output_dir is not None
            and self.logging_dir is not None
        ):
            self.auto_create_model_dir = False

        # TODO  below I make compatible with code `has_labels = False if len(self.label_names) == 0
        #  else all(inputs.get(k) is not None for k in self.label_names)` in
        #  transformers.trainer.Trainer.prediction_step, but why?
        self.label_names = ['labels']


@dataclass
class LanguageModelArguments:
    language_model_name: str = field(default='', metadata={
        "help": "Path to pretrained model or model identifier from huggingface.co/models"})
    freeze_language_model_params: bool = field(default=True, metadata={
        "help": "Whether to freeze the clip text model parameters"})
    max_seq_length: int = field(default=512, metadata={
        "help": "The maximum length (in number of tokens) for the inputs to the CLIP text model"})
    cache_dir: Optional[str] = field(default='./exps/model_config_cache', metadata={
        "help": "Where do you want to store the pretrained models downloaded from s3"})
    load_hf_model_from_cache: bool = field(default=True, )
    load_hf_pretrained: bool = field(default=True, )
    num_cat_language_model_hyperparameters: str = field(default='512,8,8,2048', metadata={})
    joint_attention_type: str = field(
        default='bert',
        metadata={"help": "bert | grouped | mlp (mean-pool num/cat tokens → MLP, no attention)"},
    )
    grouped_num_layers: int = field(default=4, metadata={"help": "Stacked GroupedBlock layers on numeric tokens"})
    grouped_cat_encoder_layers: int = field(default=2, metadata={"help": "Transformer layers on cat embeddings (0=mean pool)"})
    grouped_num_heads: int = field(default=8, metadata={"help": "Attention heads for grouped / cat encoders"})
    grouped_dropout: float = field(default=0.1, metadata={"help": "Dropout in grouped attention blocks"})
    grouped_use_cat: bool = field(default=True, metadata={"help": "Fuse cat side encoder output in grouped joint"})
    grouped_num_global_layers: int = field(default=0, metadata={"help": "Extra full-sequence Transformer layers on num tokens after grouped blocks"})
    grouped_fusion_type: str = field(default='concat', metadata={"help": "concat | cross_attn fusion of num and cat"})
    grouped_pool_only: bool = field(
        default=False,
        metadata={"help": "Shallow grouped path: pool group tokens only, no broadcast residual to feature tokens"},
    )
    use_eam: bool = field(
        default=False,
        metadata={"help": "Apply EAM (Extended Attention Mechanism) on grouped/cat joint attention"},
    )
    eam_expansion_ratio: int = field(default=4, metadata={"help": "EAM 1x1 conv channel expansion ratio"})
    c3_mode: str = field(
        default='off',
        metadata={"help": "Contrastive-path C3: off | collapse | corrupt | full"},
    )
    c3_corrupt_std: float = field(default=0.05, metadata={"help": "Gaussian std for contrastive text corrupt (R1)"})
    c3_cls_mode: str = field(
        default='off',
        metadata={"help": "Classification-path: off (raw z_joint) | corrupt (train-time noise on z_joint, no mean)"},
    )
    c3_cls_corrupt_std: float = field(
        default=0.05,
        metadata={"help": "Gaussian std for classification corrupt on z_joint"},
    )
    c3_cls_collapse: bool = field(
        default=True,
        metadata={"help": "If False, classification uses raw z_joint even when c3_mode=collapse|full"},
    )
    c3_means_path: Optional[str] = field(default=None, metadata={"help": "Path to c3_means.pt for phase 1b"})
    c3_tier2_residual_mode: str = field(
        default='subtract_text',
        metadata={"help": "tier2: subtract_text | compensate_tab_proj"},
    )
    c3_tier2_alpha: float = field(default=0.5, metadata={"help": "Scale for B(z_tab) on tab_proj compensate path"})
    c3_tier2_metadata_alpha: float = field(
        default=0.5, metadata={"help": "Scale for sector/agency offsets on tab/proj/cls"},
    )
    c3_tier2_metadata_on_text: bool = field(
        default=True, metadata={"help": "If False, metadata offsets never apply to text"},
    )
    c3_tier2_b_update: str = field(
        default='frozen',
        metadata={"help": "frozen | epoch_ridge | ema — online B refit during phase_c3"},
    )
    c3_tier2_ema_momentum: float = field(default=0.9, metadata={"help": "EMA momentum when c3_tier2_b_update=ema"})
    c3_tier2_ridge: float = field(default=1e-2, metadata={"help": "Ridge for B refit"})
    contrastive_align: str = field(
        default='tab_up',
        metadata={"help": "tab_up: proj joint 512->768 | text_down: proj text 768->512"},
    )
    cl_text_target: str = field(
        default='full',
        metadata={"help": "CL text side: full | mlp_tab | ridge_residual"},
    )
    cl_probe_path: Optional[str] = field(
        default=None,
        metadata={"help": "Frozen tab->text probe (.pt) for mlp_tab / ridge_residual targets"},
    )
    cl_probe_label_mode: str = field(
        default='none',
        metadata={"help": "Probe input: none (z_tab only) | concat_label ([z_tab, one_hot(y)])"},
    )
    cl_probe_mlp_hidden: int = field(default=128, metadata={"help": "MLP hidden dim for tab->text probe"})
    cl_probe_ridge: float = field(default=1e-2, metadata={"help": "Ridge for B(z_tab) in probe fit"})
    contrastive_proj_type: str = field(
        default='linear',
        metadata={"help": "Contrastive tab/text projector: linear | mlp (Scheme A)"},
    )
    contrastive_proj_hidden: int = field(
        default=512, metadata={"help": "Hidden dim for MLP contrastive projector"},
    )
    jepa_pred_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for JEPA MSE; 0=off (Scheme B)"},
    )
    jepa_pred_mode: str = field(
        default='proj',
        metadata={"help": "proj: MSE(proj(z_tab), sg(z_text)) same as CL | head: separate MLP(z_tab)->text"},
    )
    jepa_pred_hidden: int = field(default=256, metadata={"help": "Hidden dim when jepa_pred_mode=head"})
    cl_g_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for decomposed g loss alongside full-text CL; 0=off"},
    )
    cl_g_loss_type: str = field(
        default='mse_probe_g',
        metadata={
            "help": "Decomposed g branch: mse_probe_g | cosine_probe_g | cl_ridge_residual "
                    "(requires cl_probe_path with frozen B+MLP)",
        },
    )

    def __post_init__(self):
        if isinstance(self.num_cat_language_model_hyperparameters, str):
            self.num_cat_language_model_hyperparameters = [int(m.strip()) for m in
                                                           self.num_cat_language_model_hyperparameters.split(',')]


@dataclass
class MultimodalDataArguments:
    dataset_name: str = field(default=None, metadata={"help": ""})
    dataset_info: str = field(default='', metadata={"help": ""})
    data_path: str = field(default=None, metadata={
        'help': 'the path to the csv file containing the dataset'})
    all_description_suffix: str = field(
        default='',
        metadata={
            'help': "Suffix for merged all file, e.g. '_v2_qwen' loads "
                    "all(with_description_col)_v2_qwen.csv; empty uses legacy all(with_description_col).csv",
        },
    )
    dataset_split_strategy: str = field(
        default='random',
        metadata={
            "help": "random | rolling_window | temporal_holdout_last | rolling_window_firm_disjoint "
                    "(temporal years plus hashed firm hold-out so no firm appears in both train and test)"
        })
    train_years: str = field(default=None, metadata={
        "help": "Comma-separated years for rolling_window only (ignored for temporal_holdout_last)"})
    test_years: str = field(default=None, metadata={
        "help": "Comma-separated years for rolling_window only (ignored for temporal_holdout_last)"})
    num_train_samples: int = field(default=None, metadata={
        "help": "if not specified, for random will be 8:2 split,"
                " for rolling window will be the number of samples in the train window"})
    use_val: bool = field(default=True)
    numerical_transformer_method: str = field(default='yeo_johnson', metadata={
        'help': 'sklearn numerical transformer to preprocess numerical data',
        'choices': ['yeo_johnson', 'box_cox', 'quantile_normal', 'standard', 'none']})
    cat_columns: Optional[str] = field(
        default=None,
        metadata={
            "help": "Comma-separated categorical columns to use (must be in FEATURE_COLS). "
                    "Default: all cat fields for the dataset.",
        },
    )
    natural_language_labels: str = field(
        # default='Financially struggling company, credit-challenged enterprise, struggling business with weak credit, '
        #         'company with a poor credit rating, underperforming business with credit issues, '
        #         'enterprise with subpar creditworthiness, company facing credit difficulties,'
        #         ' business with a tarnished credit history, struggling company with credit limitations,'
        #         ' enterprise experiencing credit challenges. @ Financially sound company, '
        #         'creditworthy enterprise, strong business with good credit, company with a solid credit rating, '
        #         'profitable business with strong credit, enterprise with excellent creditworthiness, '
        #         'company with a clean credit history, successful company with strong credit, '
        #         'business with robust credit standing, enterprise with a solid track record of credit.',
        default='Poor credit@Good credit',
        metadata={
            'help': ''})

    def __post_init__(self):
        if isinstance(self.train_years, str):
            self.train_years = [int(m.strip()) for m in self.train_years.split(',')]
        if isinstance(self.test_years, str):
            self.test_years = [int(m.strip()) for m in self.test_years.split(',')]
        if isinstance(self.natural_language_labels, str):
            self.natural_language_labels = [m.strip() for m in self.natural_language_labels.split('@')]
