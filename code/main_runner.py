import glob
import json
import os
import random
from datetime import datetime

import numpy as np
import openpyxl
import pandas as pd
import torch
import torchinfo
from torch.utils.data import ConcatDataset
from transformers import AutoTokenizer, Trainer, EarlyStoppingCallback, HfArgumentParser, TrainerCallback, \
    PreTrainedTokenizerFast
from transformers.utils import logging

from crmm import runner_setup
from crmm.arguments import LanguageModelArguments, MultimodalDataArguments, CrmmTrainingArguments
from crmm.dataset.multimodal_data import MultimodalData
from crmm.dataset.multimodal_dataset import MultimodalCollator
from crmm.metrics import calc_classification_metrics_hf
from crmm.models import runner_dict
from crmm.models.clncp import CLNCP, load_clncp_from_dir, TASK_MODE_DICT
from crmm.models.clncp_config import CLNCPConfig
from crmm.runner_callback import ContrastiveEarlyStoppingCallBack, EvaluateEveryNthEpoch
from crmm.c3_tier2_callback import C3Tier2BUpdateCallback
from crmm.cl_tab_text_probe import load_tab_text_probe
from crmm.contrastive_proj import JEPATextPredictor

logger = logging.get_logger('transformers')


def _apply_c3_cli_overrides(model, language_model_args: LanguageModelArguments) -> None:
    """CLI C3 flags must win over connect/pretrain config.json (multi_task_classification)."""
    model.config.c3_mode = language_model_args.c3_mode
    model.config.c3_corrupt_std = language_model_args.c3_corrupt_std
    model.config.c3_cls_mode = language_model_args.c3_cls_mode
    model.config.c3_cls_corrupt_std = language_model_args.c3_cls_corrupt_std
    model.config.c3_cls_collapse = language_model_args.c3_cls_collapse
    model.config.contrastive_align = language_model_args.contrastive_align
    model.config.cl_text_target = language_model_args.cl_text_target
    model.config.cl_probe_label_mode = language_model_args.cl_probe_label_mode
    model.config.cl_probe_mlp_hidden = language_model_args.cl_probe_mlp_hidden
    c3 = model.c3
    c3.c3_mode = language_model_args.c3_mode
    c3.corrupt_std = language_model_args.c3_corrupt_std
    c3.c3_cls_mode = language_model_args.c3_cls_mode
    c3.cls_corrupt_std = language_model_args.c3_cls_corrupt_std
    c3.cls_collapse = language_model_args.c3_cls_collapse


def _apply_c3_tier2_runtime(model, language_model_args: LanguageModelArguments) -> None:
    c3 = model.c3
    c3.tier2_residual_mode = language_model_args.c3_tier2_residual_mode
    c3.tier2_alpha = float(language_model_args.c3_tier2_alpha)
    c3.tier2_metadata_alpha = float(language_model_args.c3_tier2_metadata_alpha)
    c3.tier2_metadata_on_text = bool(language_model_args.c3_tier2_metadata_on_text)
    c3.tier2_b_update = language_model_args.c3_tier2_b_update
    c3.tier2_ema_momentum = float(language_model_args.c3_tier2_ema_momentum)


os.environ['COMET_MODE'] = 'DISABLED'
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
# os.environ["WANDB_DISABLED"] = "true"

# 设置随机种子（可通过环境变量 CRMM_SEED 或 CLI --seed 指定）
if os.environ.get('CRMM_SEED') is not None:
    seed = int(os.environ['CRMM_SEED'])
else:
    seed = random.randint(0, 10000)
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)


def main(language_model_args: LanguageModelArguments,
         data_args: MultimodalDataArguments,
         training_args: CrmmTrainingArguments):
    # @@@@ 1. SETUP
    global seed
    seed = training_args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    training_args.seed = seed
    task = training_args.task

    # @@@@ 2. DATASET
    mm_data = MultimodalData(data_args)
    train_dataset, test_dataset, val_dataset = mm_data.get_datasets()
    n_labels = len(mm_data.label_values)
    if task == 'pretrain':
        # if pretrain task, concat train and val to unsupervised train!
        train_dataset = ConcatDataset([train_dataset, val_dataset])
        val_dataset = None

    # @@@@ 3. TOKENIZER AND MODEL
    text_tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=language_model_args.language_model_name,
        cache_dir=language_model_args.cache_dir,
        local_files_only=language_model_args.load_hf_model_from_cache
    ) if 'text' in training_args.use_modality or 'text' in training_args.fuse_modality else None
    cat_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=f"data/{data_args.dataset_name}/{data_args.dataset_name}-bpe.tokenizer.json",
        pad_token="[PAD]",
        pad_token_id=3,
        cls_token="[CLS]",
        cls_token_id=1,
        sep_token="[SEP]",
        sep_token_id=2,
        unk_token="[UNK]",
        unk_token_id=0,
        mask_token="[MASK]",
        mask_token_id=4
    ) if 'cat' in training_args.use_modality or 'cat' in training_args.fuse_modality else None
    default_model_config = CLNCPConfig(
        n_labels=n_labels,
        num_feat_dim=test_dataset.numerical_feats.shape[1],
        use_modality=training_args.use_modality,
        fuse_modality=training_args.fuse_modality,
        modality_fusion_method=training_args.modality_fusion_method,
        max_text_length=language_model_args.max_seq_length,
        language_model_cache_dir=language_model_args.cache_dir,
        language_model_name=language_model_args.language_model_name,
        language_model_local_files_only=language_model_args.load_hf_model_from_cache,
        load_hf_pretrained=language_model_args.load_hf_pretrained,
        freeze_language_model_params=language_model_args.freeze_language_model_params,
        mode=TASK_MODE_DICT[task],
        contrastive_targets=training_args.contrastive_targets,
        # Grouped num path still uses Bert embeddings; need valid vocab when cat tokenizer is off.
        cat_vocab_size=cat_tokenizer.vocab_size if cat_tokenizer is not None else 128,
        clncp_ensemble_method=training_args.clncp_ensemble_method,
        num_cat_language_model_hyperparameters=language_model_args.num_cat_language_model_hyperparameters,
        dataset_name=data_args.dataset_name,
        joint_attention_type=language_model_args.joint_attention_type,
        grouped_num_layers=language_model_args.grouped_num_layers,
        grouped_cat_encoder_layers=language_model_args.grouped_cat_encoder_layers,
        grouped_num_heads=language_model_args.grouped_num_heads,
        grouped_dropout=language_model_args.grouped_dropout,
        grouped_use_cat=language_model_args.grouped_use_cat,
        grouped_num_global_layers=language_model_args.grouped_num_global_layers,
        grouped_fusion_type=language_model_args.grouped_fusion_type,
        grouped_pool_only=language_model_args.grouped_pool_only,
        use_eam=language_model_args.use_eam,
        eam_expansion_ratio=language_model_args.eam_expansion_ratio,
        c3_mode=language_model_args.c3_mode,
        c3_corrupt_std=language_model_args.c3_corrupt_std,
        c3_cls_mode=language_model_args.c3_cls_mode,
        c3_cls_corrupt_std=language_model_args.c3_cls_corrupt_std,
        c3_cls_collapse=language_model_args.c3_cls_collapse,
        contrastive_align=language_model_args.contrastive_align,
        cl_text_target=language_model_args.cl_text_target,
        cl_probe_label_mode=language_model_args.cl_probe_label_mode,
        cl_probe_mlp_hidden=language_model_args.cl_probe_mlp_hidden,
        contrastive_proj_type=language_model_args.contrastive_proj_type,
        contrastive_proj_hidden=language_model_args.contrastive_proj_hidden,
        jepa_pred_weight=language_model_args.jepa_pred_weight,
        jepa_pred_mode=language_model_args.jepa_pred_mode,
        jepa_pred_hidden=language_model_args.jepa_pred_hidden,
        cl_g_weight=language_model_args.cl_g_weight,
        cl_g_loss_type=language_model_args.cl_g_loss_type,
    )
    if task == 'pretrain':
        if training_args.pretrained_model_dir is None:
            model = CLNCP(default_model_config)
        else:
            # i.e., continue pretraining
            model = CLNCP.from_pretrained(training_args.pretrained_model_dir)
    elif task == 'pair_match_evaluation':
        # model_config = CLNCPConfig.from_pretrained(training_args.pretrained_model_dir)
        # model_config.mode = TASK_MODE_DICT[task]  # should update to match the task
        # model = CLNCP.from_pretrained(training_args.pretrained_model_dir, config=model_config)
        model = CLNCP.from_pretrained(training_args.pretrained_model_dir, config=default_model_config)
    elif task == 'finetune_classification':
        # model_config = CLNCPConfig.from_pretrained(training_args.pretrained_model_dir)
        # # note: freeze_language_model_params can be overridden by training_args.freeze_language_model_params in run command!
        # model_config.freeze_language_model_params = language_model_args.freeze_language_model_params
        # model_config.mode = TASK_MODE_DICT[task]  # should update to match the task
        # model = CLNCP.from_pretrained(training_args.pretrained_model_dir, config=model_config)
        model = CLNCP.from_pretrained(training_args.pretrained_model_dir, config=default_model_config)
        # model.feature_extractors['num'].requires_grad_(False)
        # model.feature_extractors['cat'].requires_grad_(False)
        # model.feature_extractors['joint'].requires_grad_(False)
    elif task == 'finetune_classification_scratch':
        model = CLNCP(default_model_config)
    elif task == 'finetune_classification_evaluation':
        model = CLNCP.from_pretrained(training_args.finetuned_model_dir)
    elif task == 'multi_task_classification':
        if training_args.pretrained_model_dir is None:
            model = CLNCP(default_model_config)
        else:
            model_config = CLNCPConfig.from_pretrained(training_args.pretrained_model_dir)
            # note: freeze_language_model_params can be overridden by training_args.freeze_language_model_params in run command!
            model_config.freeze_language_model_params = language_model_args.freeze_language_model_params
            model_config.c3_mode = language_model_args.c3_mode
            model_config.c3_corrupt_std = language_model_args.c3_corrupt_std
            model_config.c3_cls_mode = language_model_args.c3_cls_mode
            model_config.c3_cls_corrupt_std = language_model_args.c3_cls_corrupt_std
            model_config.c3_cls_collapse = language_model_args.c3_cls_collapse
            model_config.contrastive_align = language_model_args.contrastive_align
            model_config.cl_text_target = language_model_args.cl_text_target
            model_config.cl_probe_label_mode = language_model_args.cl_probe_label_mode
            model_config.cl_probe_mlp_hidden = language_model_args.cl_probe_mlp_hidden
            model_config.contrastive_proj_type = language_model_args.contrastive_proj_type
            model_config.contrastive_proj_hidden = language_model_args.contrastive_proj_hidden
            model_config.jepa_pred_weight = language_model_args.jepa_pred_weight
            model_config.jepa_pred_mode = language_model_args.jepa_pred_mode
            model_config.jepa_pred_hidden = language_model_args.jepa_pred_hidden
            model = load_clncp_from_dir(training_args.pretrained_model_dir, config=model_config)
    # elif task == 'zero_shot_prediction_from_another_dataset_pretraining':
    #     # load model pretrained on another dataset
    #     pretrained_model_config = CLNCPConfig.from_pretrained(training_args.pretrained_model_dir)
    #     pretrained_model = CLNCP.from_pretrained(training_args.pretrained_model_dir, config=pretrained_model_config)
    #     # create model for current dataset
    #     model_config = CLNCPConfig(**default_model_config_params,
    #                                freeze_language_model_params=language_model_args.freeze_language_model_params,
    #                                pretrained=False)
    #     model = CLNCP(model_config)
    #     model.pretrained = True  # should manually set to pretrained
    #     # use pretrained clip text weights
    #     model.feature_extractors['text'] = pretrained_model.feature_extractors['text']
    # elif task in ['conventional_multimodal_classification', 'no_clip_classification']:
    #     model_config = CMMConfig(**default_model_config_params)
    #     model = ConventionalMultimodalClassification(model_config)
    else:
        raise ValueError(f'Unknown task: {task}')
    if language_model_args.c3_means_path:
        model.c3.load_stats(language_model_args.c3_means_path)
        logger.info(
            f'Loaded C3 stats from {language_model_args.c3_means_path} '
            f'(transform={model.c3.collapse_transform})'
        )
    if task == 'multi_task_classification' and training_args.pretrained_model_dir is not None:
        _apply_c3_cli_overrides(model, language_model_args)
        logger.info(
            'C3 CLI overrides applied after connect load: '
            f'c3_mode={model.c3.c3_mode}, c3_cls_collapse={model.c3.cls_collapse}'
        )
    _apply_c3_tier2_runtime(model, language_model_args)
    if getattr(model, 'tab_text_probe', None) is not None:
        model.cl_text_target = language_model_args.cl_text_target
        if language_model_args.cl_probe_path:
            load_tab_text_probe(language_model_args.cl_probe_path, model.tab_text_probe)
            logger.info(
                f'Loaded CL tab->text probe from {language_model_args.cl_probe_path} '
                f'(target={language_model_args.cl_text_target}, '
                f'label_mode={language_model_args.cl_probe_label_mode})'
            )
        elif language_model_args.cl_text_target != 'full':
            logger.warning(
                f'cl_text_target={language_model_args.cl_text_target} but cl_probe_path not set; '
                'contrastive will use full text until probe is loaded.'
            )
    model.contrastive_proj_type = language_model_args.contrastive_proj_type
    model.jepa_pred_weight = float(language_model_args.jepa_pred_weight)
    model.jepa_pred_mode = language_model_args.jepa_pred_mode
    model.cl_g_weight = float(language_model_args.cl_g_weight)
    model.cl_g_loss_type = language_model_args.cl_g_loss_type
    model.config.cl_g_weight = language_model_args.cl_g_weight
    model.config.cl_g_loss_type = language_model_args.cl_g_loss_type
    if language_model_args.cl_g_weight > 0 and not language_model_args.cl_probe_path:
        logger.warning(
            f'cl_g_weight={language_model_args.cl_g_weight} but cl_probe_path not set; '
            'decomposed g loss will be skipped until probe is loaded.'
        )
    if (
        language_model_args.jepa_pred_weight > 0
        and language_model_args.jepa_pred_mode == 'head'
        and getattr(model, 'jepa_predictor', None) is None
    ):
        joint_fe = model.feature_extractors.get('joint')
        text_fe = model.feature_extractors.get('text')
        if joint_fe is not None and text_fe is not None:
            model.jepa_predictor = JEPATextPredictor(
                joint_fe.get_output_dim(),
                text_fe.get_output_dim(),
                hidden_dim=int(language_model_args.jepa_pred_hidden),
            ).to(next(model.parameters()).device)
            logger.info(
                f'Created JEPA predictor (weight={language_model_args.jepa_pred_weight})'
            )
    model_config = model.config
    logger.info(f'\n{model}')
    logger.info(f'\n{torchinfo.summary(model, verbose=0)}')

    # @@@@ 4. TRAINING
    callbacks = [
        ContrastiveEarlyStoppingCallBack(training_args.contrastive_early_stopping_epoch),
        EvaluateEveryNthEpoch(val_dataset, test_dataset, n_epochs=1, csv_path=training_args.save_hist_eval_csv_path),
    ] if 'classification' in task else None
    if callbacks is not None and language_model_args.c3_tier2_b_update != 'frozen':
        from torch.utils.data import DataLoader
        tier2_loader = DataLoader(
            train_dataset,
            batch_size=training_args.per_device_train_batch_size,
            shuffle=False,
            collate_fn=MultimodalCollator(
                text_tokenizer,
                cat_tokenizer,
                language_model_args.max_seq_length,
                data_args.natural_language_labels,
            ),
            num_workers=0,
        )
        callbacks.append(C3Tier2BUpdateCallback(
            tier2_loader,
            ridge=language_model_args.c3_tier2_ridge,
        ))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset if 'evaluation' in task else val_dataset,  # can be None in pretrain
        compute_metrics=calc_classification_metrics_hf if 'evaluation' in task or 'classification' in task else None,
        callbacks=callbacks,
        data_collator=MultimodalCollator(
            text_tokenizer,
            cat_tokenizer,
            language_model_args.max_seq_length,
            data_args.natural_language_labels,
        ),
    )
    if callbacks is not None:
        callbacks[1].trainer = trainer

    if 'evaluation' not in task:
        trainer.train()
        trainer.save_model()  # manually save at end

    best_model_checkpoint = trainer.state.best_model_checkpoint
    best_step = int(best_model_checkpoint.split("-")[-1]) if best_model_checkpoint else None
    total_step = trainer.state.max_steps
    if 'evaluation' not in task:
        logger.info(f"Best model path: {best_model_checkpoint}")
        logger.info(f"Best metric value: {trainer.state.best_metric}")

    # @@@@ 5. EVALUATION
    if 'evaluation' in task or 'classification' in task:
        val_best_results = trainer.evaluate(eval_dataset=val_dataset)
        test_results = trainer.evaluate(eval_dataset=test_dataset)
        tasks_need_pretrain = ['pair_match_evaluation', 'finetune_classification']
        # if task in tasks_need_pretrain + ['zero_shot_prediction_from_another_dataset_pretraining']:
        if task in tasks_need_pretrain:
            with open(os.path.join(training_args.pretrained_model_dir, 'training_arguments.json')) as file:
                training_arguments = json.load(file)

            ckpt_dir = glob.glob(f'{training_args.pretrained_model_dir}/*/')[0]
            with open(os.path.join(ckpt_dir, 'trainer_state.json')) as file:
                trainer_state = json.load(file)

            pretrain_final_step = trainer_state['global_step']
            pretrain_max_steps = trainer_state['max_steps']
            pretrain_epoch = training_arguments['num_train_epochs']
            pretrain_model_final_ckpt_epoch = pretrain_final_step / pretrain_max_steps * pretrain_epoch
            pretrain_steps_per_epoch = pretrain_max_steps / pretrain_epoch

        basic_info = {
            'dataset': data_args.dataset_name,
            'dataset_info': data_args.dataset_info,
            'data_path': data_args.data_path,
            'task': task,
            'language_model': language_model_args.language_model_name,
            'freeze_language_model_params': model_config.freeze_language_model_params,
            'numerical': 'num' in model_config.use_modality,
            'category': 'cat' in model_config.use_modality,
            'text': 'text' in model_config.use_modality,
            'modality_fusion_method': model_config.modality_fusion_method,
            'this_exp_path': training_args.output_dir,
            'natural_language_labels': data_args.natural_language_labels if task == 'pair_match_evaluation' else None,
            'pretrain_model_path': training_args.pretrained_model_dir if task in tasks_need_pretrain else None,
            'pretrain_epoch': pretrain_epoch if task in tasks_need_pretrain else None,
            'pretrain_model_final_ckpt_epoch': pretrain_model_final_ckpt_epoch if task in tasks_need_pretrain else None,
            'pretrain_steps_per_epoch': pretrain_steps_per_epoch if task in tasks_need_pretrain else None,
            'classification_train_best_step': None if task == 'pair_match_evaluation' else best_step,
            'classification_train_total_step': None if task == 'pair_match_evaluation' else total_step,
            'classification_train_batch_size': None if task == 'pair_match_evaluation' else training_args.per_device_train_batch_size,
            'classification_train_epoch': None if task == 'pair_match_evaluation' else training_args.num_train_epochs,
        }

        save_excel(val_best_results, test_results, basic_info, training_args.save_excel_path)


def save_excel(val_best_results, test_results, basic_info, excel_path):
    logger.info(f'** save results to {excel_path}')
    val_data = {f'val_{k}': v for k, v in val_best_results.items()}
    test_data = {f'test_{k}': v for k, v in test_results.items()}

    if os.path.exists(excel_path):
        book = openpyxl.load_workbook(excel_path)
        writer = pd.ExcelWriter(excel_path, engine='openpyxl')
        writer._book = book

        if 'Sheet1' in book.sheetnames:
            startrow = writer.sheets['Sheet1'].max_row
        else:
            startrow = 0

    else:
        writer = pd.ExcelWriter(excel_path, engine='openpyxl')
        startrow = 0

    data = {**{'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, **basic_info, **val_data, **test_data, }
    # 第一部分所需的键
    keys_part1 = [
        'Timestamp', 'dataset', 'task', 'val_eval_acc', 'val_eval_roc_auc',
        'val_eval_ks', 'val_eval_gmean', 'val_eval_type1_acc', 'val_eval_type2_acc',
        'test_eval_acc', 'test_eval_roc_auc', 'test_eval_ks', 'test_eval_gmean',
        'test_eval_type1_acc', 'test_eval_type2_acc'
    ]

    # 创建两个新的字典，分别存储两部分
    part1 = {key: data[key] for key in keys_part1}
    part2 = {key: data[key] for key in data if key not in keys_part1}

    # 将第二部分转换成JSON字符串
    json_part2 = json.dumps(part2, indent=4)

    df = pd.DataFrame([{**part1, 'other_info': json_part2}])

    df.to_excel(writer, index=False, header=(startrow == 0), startrow=startrow)

    writer._save()
    writer.close()


if __name__ == '__main__':
    parser = HfArgumentParser([LanguageModelArguments, MultimodalDataArguments, CrmmTrainingArguments])
    _bert_model_args, _data_args, _training_args = parser.parse_args_into_dataclasses()
    _training_args = runner_setup.setup(_training_args, _data_args, _bert_model_args)

    main(_bert_model_args, _data_args, _training_args)
