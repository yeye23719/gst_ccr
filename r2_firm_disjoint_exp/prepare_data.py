#!/usr/bin/env python3
"""Build R2-1 data: mask firm names in GPT text; write split stats.

Does not re-call any LLM. Names/tickers/CIKs already stored in the tabular
columns are replaced in GPT_description with "the company".
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT / 'code'))

from crmm.dataset.firm_disjoint import (  # noqa: E402
    DATE_COL,
    FIRM_ID_COL,
    ID_CAT_COLUMNS,
    assign_firm_roles,
)

SRC_ROOT = EXP_ROOT.parent
LABEL_COL = {'cr': 'binaryRating', 'cr2': 'Binary Rating'}
NAME_COLS = {
    'cr': ['Name'],
    'cr2': ['Corporation'],
}
TICKER_COLS = {
    'cr': ['Symbol'],
    'cr2': ['Ticker'],
}


def _tokens_for_row(row: pd.Series, dataset: str) -> list[str]:
    tokens: list[str] = []
    for col in NAME_COLS[dataset] + TICKER_COLS[dataset] + ['CIK']:
        if col not in row.index or pd.isna(row[col]):
            continue
        val = str(row[col]).strip()
        if len(val) >= 2:
            tokens.append(val)
            # drop common legal suffixes so "Ecolab Inc." also catches "Ecolab"
            stripped = re.sub(
                r'\b(incorporated|corporation|company|limited|inc\.?|corp\.?|co\.?|ltd\.?|llc)\b\.?',
                '',
                val,
                flags=re.IGNORECASE,
            ).strip(' ,.')
            if len(stripped) >= 3 and stripped.lower() != val.lower():
                tokens.append(stripped)
    # longest first
    uniq = []
    seen = set()
    for t in sorted(tokens, key=len, reverse=True):
        key = t.lower()
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    return uniq


def mask_descriptions(df: pd.DataFrame, dataset: str) -> tuple[pd.Series, dict]:
    collapse = re.compile(r'(the company)(\s*,?\s*the company)+', re.IGNORECASE)
    n_changed = 0
    out = []
    for _, row in df.iterrows():
        text = row.get('GPT_description', '')
        if not isinstance(text, str) or not text:
            out.append(text)
            continue
        masked = text
        for tok in _tokens_for_row(row, dataset):
            masked = re.sub(re.escape(tok), 'the company', masked, flags=re.IGNORECASE)
        masked = collapse.sub('the company', masked)
        if masked != text:
            n_changed += 1
        out.append(masked)
    return pd.Series(out, index=df.index), {
        'n_rows_text_changed': n_changed,
        'n_rows': int(len(df)),
        'strategy': 'per-row Name/Ticker/CIK replacement, no LLM',
    }


def split_stats(df: pd.DataFrame, dataset: str) -> dict:
    date_col = DATE_COL[dataset]
    firm_col = FIRM_ID_COL[dataset]
    label_col = LABEL_COL[dataset]
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors='coerce')
    work['year'] = work[date_col].dt.year
    train_p = work[work['year'].between(2010, 2015)]
    test_p = work[work['year'] == 2016]
    train_assigned, test_assigned = assign_firm_roles(
        train_p[firm_col].astype(str), test_p[firm_col].astype(str),
    )
    overlap = set(train_p[firm_col].astype(str)) & set(test_p[firm_col].astype(str))
    tr = train_p[train_p[firm_col].astype(str).isin(train_assigned)]
    te = test_p[test_p[firm_col].astype(str).isin(test_assigned)]
    return {
        'firm_id_col': firm_col,
        'original_train_rows_2010_2015': int(len(train_p)),
        'original_test_rows_2016': int(len(test_p)),
        'original_test_overlap_firms': int(len(overlap)),
        'disjoint_train_firms': int(len(train_assigned)),
        'disjoint_test_firms': int(len(test_assigned)),
        'disjoint_train_rows': int(len(tr)),
        'disjoint_test_rows': int(len(te)),
        'disjoint_test_pos': int((te[label_col] == 1).sum()),
        'disjoint_test_neg': int((te[label_col] == 0).sum()),
        'dropped_identifier_cats': list(ID_CAT_COLUMNS[dataset]),
        'kept_cats': {
            'cr': ['Rating Agency Name', 'Sector'],
            'cr2': ['Rating Agency', 'SIC Code', 'Sector'],
        }[dataset],
    }


def main() -> None:
    out_stats = {}
    for dataset in ('cr', 'cr2'):
        src = SRC_ROOT / 'data' / dataset / 'all(with_description_col).csv'
        dst = EXP_ROOT / 'data' / dataset / 'all(with_description_col).csv'
        if not src.is_file():
            raise FileNotFoundError(src)
        df = pd.read_csv(src, low_memory=False)
        masked, mask_info = mask_descriptions(df, dataset)
        df = df.copy()
        df['GPT_description'] = masked
        dst.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dst, index=False)
        stats = split_stats(df, dataset)
        stats['masking'] = mask_info
        out_stats[dataset] = stats
        print(dataset, json.dumps(stats, ensure_ascii=False, indent=2))
    stats_path = EXP_ROOT / 'data' / 'split_stats.json'
    stats_path.write_text(json.dumps(out_stats, indent=2, ensure_ascii=False), encoding='utf-8')
    print('wrote', stats_path)


if __name__ == '__main__':
    main()
