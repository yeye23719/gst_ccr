#!/usr/bin/env python3
"""Aggregate val-AUC-selected GST-CCR and baseline xlsx into one CSV."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

EXP_ROOT = Path(__file__).resolve().parent
RESULTS = EXP_ROOT / 'results'


def gst_row(hist: Path, dataset: str, seed: int) -> dict | None:
    if not hist.is_file():
        return None
    df = pd.read_csv(hist)
    r = df.loc[df['val_eval_roc_auc'].idxmax()]
    return {
        'dataset': dataset,
        'seed': seed,
        'model': 'GST-CCR',
        'ACC': float(r['test_eval_acc']),
        'AUC': float(r['test_eval_roc_auc']),
        'KS': float(r['test_eval_ks']),
        'F1': float(r.get('test_eval_f1_.5threshold', r.get('test_eval_f1', 0))),
        'Type1-ACC': float(r['test_eval_type1_acc']),
        'Type2-ACC': float(r['test_eval_type2_acc']),
        'epoch': int(r['epoch']),
    }


def main() -> None:
    rows = []
    for dataset in ('cr', 'cr2'):
        ds_dir = RESULTS / dataset
        if not ds_dir.is_dir():
            continue
        for seed_dir in sorted(ds_dir.glob('seed*')):
            seed = int(seed_dir.name.replace('seed', ''))
            gst = gst_row(seed_dir / 'S1_C21' / 'hist_metrics.csv', dataset, seed)
            if gst:
                rows.append(gst)
            for name in ('ml_baselines.xlsx', 'dl_baselines.xlsx'):
                p = seed_dir / name
                if not p.is_file():
                    continue
                df = pd.read_excel(p)
                for _, r in df.iterrows():
                    rec = {'dataset': dataset, 'seed': seed}
                    rec.update({str(k): r[k] for k in df.columns})
                    rows.append(rec)
    out = RESULTS / 'r2_firm_disjoint_all_runs.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print('wrote', out, 'n=', len(rows))
    if rows:
        print(json.dumps(rows[:3], indent=2, default=str))


if __name__ == '__main__':
    main()
