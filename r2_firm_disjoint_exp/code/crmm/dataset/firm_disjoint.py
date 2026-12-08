"""Deterministic firm-disjoint assignment for R2-1 supplementary experiments.

Overlapping firms (seen in both 2010–2015 and 2016) are hashed: 20% go to
test, 80% to train. Firms that appear in only one period stay on that side.
Train rows keep 2010–2015; test rows keep 2016. No firm id appears on both
sides.
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Set, Tuple

FIRM_ID_COL = {
    'cr': 'Symbol',
    'cr2': 'CIK',
}
DATE_COL = {
    'cr': 'Date',
    'cr2': 'Rating Date',
}
ASSIGN_SALT = 'r2_firm_disjoint_v1'
OVERLAP_TEST_MOD = 5  # hash % 5 == 0 → test (~20% of overlapping firms)

NO_ID_CAT_COLUMNS = {
    'cr': 'Rating Agency Name,Sector',
    'cr2': 'Rating Agency,SIC Code,Sector',
}

ID_CAT_COLUMNS = {
    'cr': ('Name', 'Symbol', 'CIK'),
    'cr2': ('Corporation', 'CIK', 'Ticker'),
}


def _firm_hash(firm_id: str, salt: str = ASSIGN_SALT) -> int:
    digest = hashlib.md5(f'{salt}|{firm_id}'.encode('utf-8')).hexdigest()
    return int(digest[:8], 16)


def assign_firm_roles(
    train_period_firms: Iterable[str],
    test_period_firms: Iterable[str],
    salt: str = ASSIGN_SALT,
    overlap_mod: int = OVERLAP_TEST_MOD,
) -> Tuple[Set[str], Set[str]]:
    train_period = {str(x) for x in train_period_firms}
    test_period = {str(x) for x in test_period_firms}
    only_train = train_period - test_period
    only_test = test_period - train_period
    both = train_period & test_period

    train_assigned = set(only_train)
    test_assigned = set(only_test)
    for firm in both:
        if _firm_hash(firm, salt) % overlap_mod == 0:
            test_assigned.add(firm)
        else:
            train_assigned.add(firm)
    return train_assigned, test_assigned
