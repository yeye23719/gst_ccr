#!/usr/bin/env python3
"""Same temporal split as the main experiment, identity columns removed.

Split: rolling_window, train 2010-2015, test 2016.
Data: repository data/cr and data/cr2 (original GPT text, not the masked copy).
Cat columns exclude Name/Symbol/CIK and Corporation/CIK/Ticker.
Results go to results_noid/ and are not mixed with firm-disjoint runs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
CODE_ROOT = EXP_ROOT / 'code'
REPO_DATA = EXP_ROOT.parent / 'data'
RESULTS = EXP_ROOT / 'results_noid'
sys.path.insert(0, str(CODE_ROOT))

from crmm.dataset.firm_disjoint import NO_ID_CAT_COLUMNS  # noqa: E402

TRAIN_YEARS = '2010,2011,2012,2013,2014,2015'
TEST_YEARS = '2016'
SPLIT = 'rolling_window'
EPOCHS = 100
SEEDS = [1024, 256, 42, 3407, 114514, 0]
DATASET_CFG = {
    'cr': {'batch_size': 256, 'hp': '512,8,8,2048'},
    'cr2': {'batch_size': 512, 'hp': '256,4,4,1024'},
}
S1_ARGS = [
    '--joint_attention_type', 'grouped',
    '--grouped_num_layers', '1',
    '--grouped_cat_encoder_layers', '2',
    '--grouped_use_cat', 'True',
    '--grouped_num_global_layers', '0',
    '--grouped_pool_only', 'True',
]


def _parse_seeds(text: str) -> list[int]:
    if text.strip().lower() == 'all':
        return list(SEEDS)
    return [int(x) for x in text.replace(',', ' ').split() if x.strip()]


def _env_with_seed(seed: int) -> dict:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(CODE_ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    env['HF_ENDPOINT'] = env.get('HF_ENDPOINT', 'https://hf-mirror.com')
    env['CRMM_SEED'] = str(seed)
    env['GLOBAL_SEED'] = str(seed)
    return env


def _run(cmd: list[str], env: dict, dry_run: bool) -> bool:
    print('>>>', ' '.join(cmd), flush=True)
    if dry_run:
        return True
    try:
        subprocess.run(cmd, check=True, cwd=str(EXP_ROOT), env=env)
        return True
    except subprocess.CalledProcessError as exc:
        print(f'FAILED exit={exc.returncode}: {cmd[1]}', flush=True)
        return False


def _hist_ready(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open() as f:
        n = sum(1 for _ in f) - 1
    if n >= 100:
        return True
    print(f'incomplete {path} rows={n}, rerun', flush=True)
    path.unlink()
    return False


def _gst_cmd(dataset: str, run_dir: Path, spec_c3: str, means_path: Path | None, seed: int) -> list[str]:
    cfg = DATASET_CFG[dataset]
    cmd = [
        sys.executable, str(CODE_ROOT / 'main_runner.py'),
        '--root_dir', str(EXP_ROOT / 'exps'),
        '--fixed_output_dir', str(run_dir),
        '--seed', str(seed),
        '--task', 'multi_task_classification',
        '--per_device_train_batch_size', str(cfg['batch_size']),
        '--per_device_eval_batch_size', '40',
        '--num_train_epochs', str(EPOCHS),
        '--data_path', str(REPO_DATA / dataset),
        '--dataset_name', dataset,
        '--dataset_split_strategy', SPLIT,
        '--train_years', TRAIN_YEARS,
        '--test_years', TEST_YEARS,
        '--cat_columns', NO_ID_CAT_COLUMNS[dataset],
        '--dataset_info', f'noid_{dataset}_{run_dir.name}',
        '--use_modality', 'num,cat,text',
        '--fuse_modality', 'num,cat',
        '--contrastive_targets', 'joint,text',
        '--freeze_language_model_params', 'True',
        '--language_model_name',
        'mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis',
        '--num_cat_language_model_hyperparameters', cfg['hp'],
        '--cache_dir', str(EXP_ROOT / 'exps' / 'model_config_cache'),
        '--load_hf_model_from_cache', 'True',
        '--dataloader_num_workers', '4',
        '--logging_steps', '10',
        '--eval_strategy', 'epoch',
        '--save_strategy', 'epoch',
        '--save_total_limit', '1',
        '--load_best_model_at_end', 'False',
        '--save_hist_eval_csv_path', str(run_dir / 'hist_metrics.csv'),
        '--save_excel_path', str(run_dir / 'summary.xlsx'),
        '--clncp_ensemble_method', 'weighted_avg',
        '--c3_mode', spec_c3,
        '--c3_cls_collapse', 'True',
        *S1_ARGS,
    ]
    if means_path is not None and spec_c3 == 'collapse':
        cmd.extend(['--c3_means_path', str(means_path)])
    return cmd


def run_gst(datasets: list[str], seeds: list[int], dry_run: bool) -> None:
    for dataset in datasets:
        for seed in seeds:
            env = _env_with_seed(seed)
            s1_dir = RESULTS / dataset / f'seed{seed}' / 'S1'
            full_dir = RESULTS / dataset / f'seed{seed}' / 'S1_C21'
            means_path = RESULTS / 'c3_means' / f'{dataset}_seed{seed}_S1.pt'
            s1_dir.mkdir(parents=True, exist_ok=True)
            full_dir.mkdir(parents=True, exist_ok=True)
            means_path.parent.mkdir(parents=True, exist_ok=True)

            if _hist_ready(s1_dir / 'hist_metrics.csv') and not dry_run:
                print(f'skip existing {s1_dir / "hist_metrics.csv"}', flush=True)
            else:
                _run(_gst_cmd(dataset, s1_dir, 'off', None, seed), env, dry_run)

            if means_path.is_file() and not dry_run:
                print(f'skip existing {means_path}', flush=True)
            elif _hist_ready(s1_dir / 'hist_metrics.csv') or dry_run:
                _run([
                    sys.executable, str(EXP_ROOT / 'scripts' / 'compute_c3_means.py'),
                    '--model_dir', str(s1_dir / 'output'),
                    '--dataset_name', dataset,
                    '--data_path', str(REPO_DATA / dataset),
                    '--out_path', str(means_path),
                    '--dataset_split_strategy', SPLIT,
                    '--train_years', TRAIN_YEARS,
                    '--test_years', TEST_YEARS,
                    '--cat_columns', NO_ID_CAT_COLUMNS[dataset],
                ], env, dry_run)

            if _hist_ready(full_dir / 'hist_metrics.csv') and not dry_run:
                print(f'skip existing {full_dir / "hist_metrics.csv"}', flush=True)
            elif means_path.is_file() or dry_run:
                _run(_gst_cmd(dataset, full_dir, 'collapse', means_path, seed), env, dry_run)


def run_ml(datasets: list[str], seeds: list[int], dry_run: bool) -> None:
    for dataset in datasets:
        for seed in seeds:
            env = _env_with_seed(seed)
            out = RESULTS / dataset / f'seed{seed}' / 'ml_baselines.xlsx'
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.is_file() and not dry_run:
                print(f'skip existing {out}', flush=True)
                continue
            _run([
                sys.executable, str(EXP_ROOT / 'baselines' / 'ml_benchmark_model_comparison.py'),
                '--data_path', str(REPO_DATA / dataset),
                '--dataset_name', dataset,
                '--dataset_split_strategy', SPLIT,
                '--train_years', TRAIN_YEARS,
                '--test_years', TEST_YEARS,
                '--cat_columns', NO_ID_CAT_COLUMNS[dataset],
                '--excel_path', str(out),
            ], env, dry_run)


def run_dl(datasets: list[str], seeds: list[int], dry_run: bool) -> None:
    for dataset in datasets:
        cfg = DATASET_CFG[dataset]
        for seed in seeds:
            env = _env_with_seed(seed)
            out = RESULTS / dataset / f'seed{seed}' / 'dl_baselines.xlsx'
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.is_file() and not dry_run:
                print(f'skip existing {out}', flush=True)
                continue
            _run([
                sys.executable, str(EXP_ROOT / 'baselines' / 'pytorch_tabular_model_comparison.py'),
                '--data_path', str(REPO_DATA / dataset),
                '--dataset_name', dataset,
                '--dataset_split_strategy', SPLIT,
                '--train_years', TRAIN_YEARS,
                '--test_years', TEST_YEARS,
                '--cat_columns', NO_ID_CAT_COLUMNS[dataset],
                '--epochs', str(EPOCHS),
                '--batch_size', str(cfg['batch_size']),
                '--excel_path', str(out),
            ], env, dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', default='cr,cr2')
    parser.add_argument('--seeds', default='all', help='all | comma/space list')
    parser.add_argument('--which', default='all', choices=['all', 'gst', 'ml', 'dl'])
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    seeds = _parse_seeds(args.seeds)
    print(json.dumps({
        'datasets': datasets,
        'seeds': seeds,
        'split': SPLIT,
        'data': str(REPO_DATA),
        'results': str(RESULTS),
        'cat_columns': NO_ID_CAT_COLUMNS,
        'which': args.which,
    }, indent=2), flush=True)

    if args.which == 'all':
        for seed in seeds:
            run_gst(datasets, [seed], args.dry_run)
            run_ml(datasets, [seed], args.dry_run)
            run_dl(datasets, [seed], args.dry_run)
        return
    if args.which == 'gst':
        run_gst(datasets, seeds, args.dry_run)
    elif args.which == 'ml':
        run_ml(datasets, seeds, args.dry_run)
    else:
        run_dl(datasets, seeds, args.dry_run)


if __name__ == '__main__':
    main()
