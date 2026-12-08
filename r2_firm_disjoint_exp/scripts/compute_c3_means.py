#!/usr/bin/env python3
"""Estimate C3 collapse means on the training set (train split only, no grad)."""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerFast

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'code'))
sys.path.insert(0, PROJECT_ROOT)

from crmm.arguments import LanguageModelArguments, MultimodalDataArguments
from crmm.dataset.multimodal_data import MultimodalData
from crmm.dataset.multimodal_dataset import MultimodalCollator
from crmm.models.clncp import CLNCP, load_clncp_from_dir
from crmm.models.clncp_config import CLNCPConfig


def build_model_and_data(model_dir: str, dataset_name: str, data_path: str, language_model_args, data_args):
    model = load_clncp_from_dir(model_dir)
    model.eval()

    text_tokenizer = AutoTokenizer.from_pretrained(
        language_model_args.language_model_name,
        cache_dir=language_model_args.cache_dir,
        local_files_only=language_model_args.load_hf_model_from_cache,
    )
    cat_tok_path = os.path.join(PROJECT_ROOT, 'data', dataset_name, f'{dataset_name}-bpe.tokenizer.json')
    cat_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=cat_tok_path,
        pad_token="[PAD]",
        pad_token_id=3,
        cls_token="[CLS]",
        cls_token_id=1,
        sep_token="[SEP]",
        sep_token_id=2,
        unk_token="[UNK]",
        unk_token_id=0,
        mask_token="[MASK]",
        mask_token_id=4,
    )
    collator = MultimodalCollator(
        text_tokenizer,
        cat_tokenizer,
        language_model_args.max_seq_length,
        data_args.natural_language_labels,
    )

    mm_data = MultimodalData(data_args)
    train_dataset, _, _ = mm_data.get_datasets()
    loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=False,
        collate_fn=collator,
        num_workers=4,
    )
    return model, loader


@torch.no_grad()
def compute_means(model: CLNCP, loader: DataLoader, device: torch.device, class_conditional: bool):
    sum_tab = torch.zeros(model.c3.mean_tab.shape, device=device)
    sum_text = torch.zeros(model.c3.mean_text.shape, device=device)
    sum_tab_proj = torch.zeros(model.c3.mean_tab_proj.shape, device=device)
    sum_tab_c = torch.zeros(2, model.c3.mean_tab.shape[0], device=device)
    sum_text_c = torch.zeros(2, model.c3.mean_text.shape[0], device=device)
    sum_tab_proj_c = torch.zeros(2, model.c3.mean_tab_proj.shape[0], device=device)
    count = 0
    count_c = torch.zeros(2, device=device)

    contrastive_targets = list(model.contrastive_targets)
    m1 = contrastive_targets[1] if contrastive_targets[0] == 'text' else contrastive_targets[0]

    for batch in loader:
        batch_on_device = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch_on_device[k] = v.to(device)
            elif isinstance(v, dict):
                batch_on_device[k] = {
                    dk: dv.to(device) if isinstance(dv, torch.Tensor) else dv
                    for dk, dv in v.items()
                }
            else:
                batch_on_device[k] = v

        modality_features = model.modality_features_step(batch_on_device)
        z_tab = modality_features[m1]
        z_text = modality_features['text']
        if getattr(model, 'contrastive_align', 'tab_up') == 'text_down':
            z_text = model._project_text_for_contrastive(z_text)
            z_proj = z_tab
        else:
            z_proj = model._project_tab_for_contrastive(z_tab)
        labels = batch_on_device['labels'].long()

        b = z_tab.size(0)
        sum_tab += z_tab.sum(dim=0)
        sum_text += z_text.sum(dim=0)
        sum_tab_proj += z_proj.sum(dim=0)
        count += b

        if class_conditional:
            for c in (0, 1):
                mask = labels == c
                n = int(mask.sum().item())
                if n == 0:
                    continue
                sum_tab_c[c] += z_tab[mask].sum(dim=0)
                sum_text_c[c] += z_text[mask].sum(dim=0)
                sum_tab_proj_c[c] += z_proj[mask].sum(dim=0)
                count_c[c] += n

    mean_tab = sum_tab / count
    mean_text = sum_text / count
    mean_tab_proj = sum_tab_proj / count

    payload = {
        'mean_tab': mean_tab.cpu(),
        'mean_text': mean_text.cpu(),
        'mean_tab_proj': mean_tab_proj.cpu(),
        'class_conditional': class_conditional,
        'metadata': {
            'n_train_samples': int(count),
            'class_conditional': class_conditional,
        },
    }

    if class_conditional:
        payload['mean_tab_class'] = torch.stack([
            sum_tab_c[0] / count_c[0].clamp(min=1),
            sum_tab_c[1] / count_c[1].clamp(min=1),
        ]).cpu()
        payload['mean_text_class'] = torch.stack([
            sum_text_c[0] / count_c[0].clamp(min=1),
            sum_text_c[1] / count_c[1].clamp(min=1),
        ]).cpu()
        payload['mean_tab_proj_class'] = torch.stack([
            sum_tab_proj_c[0] / count_c[0].clamp(min=1),
            sum_tab_proj_c[1] / count_c[1].clamp(min=1),
        ]).cpu()
        payload['metadata']['count_class_0'] = int(count_c[0].item())
        payload['metadata']['count_class_1'] = int(count_c[1].item())

    return payload, int(count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', required=True, help='CLNCP output dir with config.json + weights')
    parser.add_argument('--dataset_name', choices=['cr', 'cr2', 'cr_new'], required=True)
    parser.add_argument('--data_path', default=None)
    parser.add_argument(
        '--all_description_suffix',
        default='',
        help="e.g. '_v2_qwen' → all(with_description_col)_v2_qwen.csv",
    )
    parser.add_argument('--out_path', default=None, help='Default: <model_dir>/../c3_means.pt')
    parser.add_argument(
        '--class_conditional',
        action='store_true',
        help='Per binary label (0/1) means for tab/text/proj; inference uses avg of class centers',
    )
    parser.add_argument(
        '--source_tag',
        default=None,
        help='Metadata tag, e.g. connect | phase_c3',
    )
    parser.add_argument('--dataset_split_strategy', default='temporal_holdout_last')
    parser.add_argument('--train_years', default=None, help='Comma-separated, for rolling_window')
    parser.add_argument('--test_years', default=None, help='Comma-separated, for rolling_window')
    parser.add_argument('--cat_columns', default=None, help='Comma-separated cat fields (no firm IDs)')
    args = parser.parse_args()

    data_path = args.data_path or os.path.join(PROJECT_ROOT, 'data', args.dataset_name)
    out_path = args.out_path or os.path.join(
        os.path.dirname(args.model_dir.rstrip('/')), 'c3_means.pt'
    )

    lm_args = LanguageModelArguments(
        language_model_name='mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis',
        cache_dir=os.path.join(PROJECT_ROOT, 'exps', 'model_config_cache'),
        load_hf_model_from_cache=True,
    )
    cfg_path = os.path.join(args.model_dir, 'config.json')
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            cfg_json = json.load(f)
        if cfg_json.get('language_model_name'):
            lm_args.language_model_name = cfg_json['language_model_name']
        if cfg_json.get('language_model_cache_dir'):
            lm_args.cache_dir = cfg_json['language_model_cache_dir']

    data_args = MultimodalDataArguments(
        dataset_name=args.dataset_name,
        data_path=data_path,
        dataset_split_strategy=args.dataset_split_strategy,
        train_years=args.train_years,
        test_years=args.test_years,
        all_description_suffix=args.all_description_suffix or '',
        cat_columns=args.cat_columns,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, loader = build_model_and_data(
        args.model_dir, args.dataset_name, data_path, lm_args, data_args
    )
    model.to(device)

    payload, count = compute_means(model, loader, device, args.class_conditional)
    payload['metadata']['model_dir'] = args.model_dir
    payload['metadata']['dataset_name'] = args.dataset_name
    payload['metadata']['data_path'] = data_path
    payload['metadata']['contrastive_align'] = getattr(model, 'contrastive_align', 'tab_up')
    payload['contrastive_align'] = payload['metadata']['contrastive_align']
    if args.source_tag:
        payload['metadata']['source_tag'] = args.source_tag

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    torch.save(payload, out_path)
    print(f'Saved C3 means ({count} train samples) to {out_path}')
    print(f'  class_conditional: {args.class_conditional}')
    print(f'  mean_tab norm: {payload["mean_tab"].norm().item():.4f}')
    print(f'  mean_text norm: {payload["mean_text"].norm().item():.4f}')
    print(f'  mean_tab_proj norm: {payload["mean_tab_proj"].norm().item():.4f}')
    if args.class_conditional:
        d0 = payload['mean_tab_class'][0].norm().item()
        d1 = payload['mean_tab_class'][1].norm().item()
        print(f'  mean_tab_class[0] norm: {d0:.4f}  [1] norm: {d1:.4f}')


if __name__ == '__main__':
    main()
