#!/usr/bin/env python3
"""Table 2 style per-dataset rankings from hist_metrics.csv (val-AUC selection)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

VARIANTS = ['PaperBERT', 'S1', 'S1_C21']
LABELS = {
    'PaperBERT': 'CMML',
    'S1': 'CMML+S1',
    'S1_C21': 'CMML+S1+Collapse',
}
METRICS = [
    ('ACC', 'test_eval_acc'),
    ('AUC', 'test_eval_roc_auc'),
    ('KS', 'test_eval_ks'),
    ('Type1-ACC', 'test_eval_type1_acc'),
    ('Type2-ACC', 'test_eval_type2_acc'),
]


def rank_dataset(results_root: Path, ds_key: str, ds_name: str) -> dict:
    rows = []
    metric_ranks = {v: [] for v in VARIANTS}
    epochs = {}
    for var in VARIANTS:
        df = pd.read_csv(results_root / ds_key / var / 'hist_metrics.csv')
        r = df.loc[df['val_eval_roc_auc'].idxmax()]
        epochs[var] = int(r['epoch'])

    for mname, col in METRICS:
        vals = []
        for var in VARIANTS:
            df = pd.read_csv(results_root / ds_key / var / 'hist_metrics.csv')
            vals.append(float(df.loc[df['val_eval_roc_auc'].idxmax()][col]))
        rk = stats.rankdata(-np.array(vals), method='average')
        row = {'metric': mname}
        for i, var in enumerate(VARIANTS):
            row[var] = {'rank': float(rk[i]), 'value': vals[i]}
            metric_ranks[var].append(float(rk[i]))
        rows.append(row)

    agg = {var: float(np.mean(metric_ranks[var])) for var in VARIANTS}
    return {'dataset': ds_name, 'ds_key': ds_key, 'epochs': epochs, 'metrics': rows, 'aggregate': agg}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_root', type=Path, required=True)
    parser.add_argument('--out_json', type=Path, default=None)
    args = parser.parse_args()

    out = {
        'selection': 'val_eval_roc_auc max → test metrics',
        'datasets': [
            rank_dataset(args.results_root, 'cr', 'CCR-S'),
            rank_dataset(args.results_root, 'cr2', 'CCR-L'),
        ],
    }
    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
