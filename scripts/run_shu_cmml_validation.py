#!/usr/bin/env python3
"""Validate S1 and C21 on top of 舒志强 paper CMML protocol.

Baseline = Paper CMML (BERT joint, c3 off), identical protocol to my_code/run_rolling_cr*.sh:
  rolling_window train 2010–2015, test 2016
  100 epochs, weighted_avg ensemble
  cr:  batch=256, hp=512,8,8,2048
  cr2: batch=512, hp=256,4,4,1024
  No load_best_model_at_end (train full 100ep; metrics from hist, same as paper)

Text profiles (all_description_suffix → data file):
  gpt (default)     — data/*/all(with_description_col).csv  (GPT-3.5, current main data)
  fin_anllm         — data/*/all(with_description_col)_fin_anllm.csv  (Fin-AnLLM-AC, my_code default)

Add-ons (ONLY change vs baseline):
  S1     — grouped S1 k1 pool_only, c3 off
  S1_C21 — grouped S1 + C21 collapse (means from S1 run)

Reporting (same rule for all variants):
  Primary: test metrics at epoch with max val_eval_roc_auc (reproduces CCR-L paper row)
  Also logged: paper table reference + peak test AUC

Usage:
  python scripts/run_shu_cmml_validation.py
  python scripts/run_shu_cmml_validation.py --text_profile fin_anllm
  python scripts/run_shu_cmml_validation.py --datasets cr2 --variants PaperBERT,S1,S1_C21
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEXT_PROFILES = {
    'gpt': {
        'suffix': '',
        'label': 'GPT-3.5 (legacy, main data/all(with_description_col).csv)',
        'results_root': PROJECT_ROOT / 'results',
        'exp_root': PROJECT_ROOT / 'exps',
    },
    'fin_anllm': {
        'suffix': '_fin_anllm',
        'label': 'Fin-AnLLM-AC (my_code all(with_description_col).csv)',
        'results_root': PROJECT_ROOT / 'shu_cmml_validation_fin_anllm_results',
        'exp_root': PROJECT_ROOT / 'exps' / 'shu_cmml_validation_fin_anllm',
    },
}

TRAIN_YEARS = '2010,2011,2012,2013,2014,2015'
TEST_YEARS = '2016'
EPOCHS = 100

S1_ARGS = [
    '--joint_attention_type', 'grouped',
    '--grouped_num_layers', '1',
    '--grouped_cat_encoder_layers', '2',
    '--grouped_use_cat', 'True',
    '--grouped_num_global_layers', '0',
    '--grouped_pool_only', 'True',
]

DATASET_CFG = {
    'cr': {'batch_size': 256, 'hp': '512,8,8,2048'},
    'cr2': {'batch_size': 512, 'hp': '256,4,4,1024'},
}

PAPER_TABLE = {
    'cr': {'acc': 0.8154, 'auc': 0.9079, 'ks': 0.6597, 'recall': 0.8324, 'f1': 0.8058},
    'cr2': {'acc': 0.9025, 'auc': 0.9571, 'ks': 0.8088, 'recall': 0.9226, 'f1': 0.9134},
}

VARIANTS = {
    'PaperBERT': {
        'label': '舒志强 CMML baseline (BERT joint)',
        'joint_attention_type': 'bert',
        'c3_mode': 'off',
        'extra_args': [],
    },
    'S1': {
        'label': 'Paper protocol + S1 grouped',
        'joint_attention_type': 'grouped',
        'c3_mode': 'off',
        'extra_args': S1_ARGS,
    },
    'S1_C21': {
        'label': 'Paper protocol + S1 + C21 collapse',
        'joint_attention_type': 'grouped',
        'c3_mode': 'collapse',
        'extra_args': S1_ARGS,
        'means_from': 'S1',
    },
}


def _cmd(
    run_dir: Path,
    dataset: str,
    tag: str,
    spec: dict,
    means_path: Path | None,
    text_suffix: str,
    exp_root: Path,
) -> list[str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    hist = run_dir / 'hist_metrics.csv'
    if hist.exists():
        hist.unlink()
    cfg = DATASET_CFG[dataset]
    cmd = [
        sys.executable, str(PROJECT_ROOT / 'code' / 'main_runner.py'),
        '--root_dir', str(exp_root),
        '--fixed_output_dir', str(run_dir),
        '--task', 'multi_task_classification',
        '--per_device_train_batch_size', str(cfg['batch_size']),
        '--per_device_eval_batch_size', '40',
        '--num_train_epochs', str(EPOCHS),
        '--data_path', str(PROJECT_ROOT / 'data' / dataset),
        '--dataset_name', dataset,
        '--dataset_split_strategy', 'rolling_window',
        '--train_years', TRAIN_YEARS,
        '--test_years', TEST_YEARS,
        '--dataset_info', tag,
        '--all_description_suffix', text_suffix,
        '--use_modality', 'num,cat,text',
        '--fuse_modality', 'num,cat',
        '--contrastive_targets', 'joint,text',
        '--freeze_language_model_params', 'True',
        '--language_model_name',
        'mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis',
        '--num_cat_language_model_hyperparameters', cfg['hp'],
        '--cache_dir', str(PROJECT_ROOT / 'exps' / 'model_config_cache'),
        '--load_hf_model_from_cache', 'True',
        '--dataloader_num_workers', '4',
        '--logging_steps', '10',
        '--eval_strategy', 'epoch',
        '--save_strategy', 'epoch',
        '--save_total_limit', '1',
        '--load_best_model_at_end', 'False',
        '--save_hist_eval_csv_path', str(hist),
        '--save_excel_path', str(run_dir / 'summary.xlsx'),
        '--clncp_ensemble_method', 'weighted_avg',
        '--c3_mode', spec['c3_mode'],
        '--c3_cls_collapse', 'True',
        '--joint_attention_type', spec['joint_attention_type'],
    ]
    cmd.extend(spec.get('extra_args', []))
    if means_path and spec['c3_mode'] == 'collapse':
        cmd.extend(['--c3_means_path', str(means_path)])
    return cmd


def _run(cmd: list[str], dry_run: bool) -> None:
    print('>>>', ' '.join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def _compute_means(
    dataset: str,
    model_dir: Path,
    dry_run: bool,
    means_root: Path,
    text_suffix: str,
) -> Path:
    out = means_root / f'{dataset}_S1.pt'
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file() and not dry_run:
        return out
    cmd = [
        sys.executable, str(PROJECT_ROOT / 'scripts' / 'compute_c3_means.py'),
        '--model_dir', str(model_dir / 'output'),
        '--dataset_name', dataset,
        '--out_path', str(out),
        '--dataset_split_strategy', 'rolling_window',
        '--train_years', TRAIN_YEARS,
        '--test_years', TEST_YEARS,
        '--all_description_suffix', text_suffix,
    ]
    _run(cmd, dry_run)
    return out


def _extract(hist: Path) -> dict | None:
    if not hist.is_file():
        return None
    import pandas as pd
    df = pd.read_csv(hist)
    cols = ['test_eval_acc', 'test_eval_roc_auc', 'test_eval_ks', 'test_eval_recall', 'test_eval_f1']
    out = {}
    if 'val_eval_roc_auc' in df.columns:
        r = df.loc[df['val_eval_roc_auc'].idxmax()]
        out['val_auc_sel'] = {
            'epoch': int(r['epoch']),
            'acc': float(r['test_eval_acc']),
            'auc': float(r['test_eval_roc_auc']),
            'ks': float(r['test_eval_ks']),
            'recall': float(r['test_eval_recall']),
            'f1': float(r['test_eval_f1']),
        }
    rpk = df.loc[df['test_eval_roc_auc'].idxmax()]
    out['peak_test_auc'] = {
        'epoch': int(rpk['epoch']),
        'acc': float(rpk['test_eval_acc']),
        'auc': float(rpk['test_eval_roc_auc']),
        'ks': float(rpk['test_eval_ks']),
        'recall': float(rpk['test_eval_recall']),
        'f1': float(rpk['test_eval_f1']),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', default='cr,cr2')
    parser.add_argument('--variants', default='PaperBERT,S1,S1_C21')
    parser.add_argument(
        '--text_profile',
        default='gpt',
        choices=sorted(TEXT_PROFILES),
        help='gpt=legacy GPT text; fin_anllm=Fin-AnLLM-AC text from my_code',
    )
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()

    profile = TEXT_PROFILES[args.text_profile]
    results_root: Path = profile['results_root']
    means_root: Path = results_root / 'c3_means'
    text_suffix: str = profile['suffix']
    exp_root: Path = profile['exp_root']

    for dataset in [d.strip() for d in args.datasets.split(',') if d.strip()]:
        data_file = PROJECT_ROOT / 'data' / dataset / f'all(with_description_col){text_suffix}.csv'
        if not data_file.is_file() and not args.dry_run:
            raise FileNotFoundError(f'Missing text data: {data_file}')

    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    keys = [k.strip() for k in args.variants.split(',') if k.strip()]
    results_root.mkdir(parents=True, exist_ok=True)

    summary = {
        'protocol': '舒志强 paper: rolling 2010-15/2016, 100ep, BERT CMML baseline, hist-based metrics',
        'text_profile': args.text_profile,
        'text_source': profile['label'],
        'all_description_suffix': text_suffix,
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'paper_table_reference': PAPER_TABLE,
        'selection_rule': 'val_eval_roc_auc max → test metrics (primary); peak test AUC (secondary)',
        'datasets': {},
    }

    for dataset in datasets:
        summary['datasets'][dataset] = {'variants': {}}
        for key in keys:
            if key not in VARIANTS:
                raise SystemExit(f'Unknown variant {key!r}')
            spec = VARIANTS[key]
            run_dir = results_root / dataset / key
            means_path = None
            if spec.get('means_from'):
                src = results_root / dataset / spec['means_from']
                if not (src / 'output' / 'config.json').is_file() and not args.dry_run:
                    raise FileNotFoundError(f'Run {spec["means_from"]} first: {src}')
                means_path = _compute_means(
                    dataset, src, args.dry_run, means_root, text_suffix,
                )
            tag = f'shu_{args.text_profile}_{dataset}_{key}'
            _run(
                _cmd(run_dir, dataset, tag, spec, means_path, text_suffix, exp_root),
                args.dry_run,
            )
            metrics = _extract(run_dir / 'hist_metrics.csv')
            summary['datasets'][dataset]['variants'][key] = {
                'label': spec['label'],
                'dir': str(run_dir),
                'metrics': metrics,
            }

    out = results_root / 'COMPARISON.json'
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
