#!/usr/bin/env python3
"""Copy CCR-New splits and remove company names from the training text only."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

SRC = Path('/root/autodl-tmp/core_gpt_cmml_s1_collapse/jinrong/new_cr3')
DST = Path('/root/autodl-tmp/core_gpt_cmml_s1_collapse/r2_firm_disjoint_exp/data/cr_new')
CAT_COLS = ['industry_level_1', 'industry_level_2']


def mask_name(text: str, name: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return '' if not isinstance(text, str) else text
    if not isinstance(name, str) or not name.strip():
        return text
    masked = re.sub(re.escape(name.strip()), 'the company', text, flags=re.IGNORECASE)
    masked = re.sub(r'(the company)(\s*,?\s*the company)+', 'the company', masked, flags=re.IGNORECASE)
    return masked


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(SRC / 'train.csv')
    val = pd.read_csv(SRC / 'val.csv')
    test = pd.read_csv(SRC / 'test.csv')
    before = 0
    after = 0
    texts = []
    for name, text in zip(train['company_name'].astype(str), train['GPT_description'].fillna('').astype(str)):
        if name.strip() and name.lower() in text.lower():
            before += 1
        masked = mask_name(text, name)
        if name.strip() and name.lower() in masked.lower():
            after += 1
        texts.append(masked)
    train['GPT_description'] = texts
    for df in (train, val, test):
        df['rating_agency'] = 'none'
    train.to_csv(DST / 'train.csv', index=False)
    val.to_csv(DST / 'val.csv', index=False)
    test.to_csv(DST / 'test.csv', index=False)

    selected = train[CAT_COLS].fillna('NA').astype(str)
    txt = DST / 'cat_data.txt'
    selected.to_csv(txt, sep='\t', index=False)
    tokenizer = Tokenizer(BPE(unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(special_tokens=['[UNK]', '[CLS]', '[SEP]', '[PAD]', '[MASK]'])
    tokenizer.train([str(txt)], trainer)
    tokenizer.save(str(DST / 'cr_new-bpe.tokenizer.json'))
    print(f'wrote {DST}')
    print(f'rows train/val/test {len(train)} {len(val)} {len(test)}')
    print(f'company name in train text before {before} after {after}')


if __name__ == '__main__':
    main()
