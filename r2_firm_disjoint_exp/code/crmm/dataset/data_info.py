# Last calendar year held out for test; all other years in the dataset go to train+val.
TEMPORAL_HOLDOUT_TEST_YEAR = {
    'cr': 2016,
    'cr2': 2016,
}

# Financial ratio groups (column order must match FEATURE_COLS['*']['num']).
NUM_FEATURE_GROUPS = {
  # cr2 — prototypewithatten0.ipynb (6 groups, 16 features)
    'cr2': [
        [0],
        [1, 2],
        [3, 4, 5, 6, 7, 8],
        [9],
        [10, 11, 12, 13],
        [14, 15],
    ],
    # cr_new uses the same 16-ratio layout as cr2.
    'cr_new': [
        [0],
        [1, 2],
        [3, 4, 5, 6, 7, 8],
        [9],
        [10, 11, 12, 13],
        [14, 15],
    ],
    # cr — prototypewithatten3.ipynb (7 groups, 25 features)
    'cr': [
        [0, 1, 2],
        [3, 4, 5, 6],
        [7, 8, 9, 10, 11, 12, 13],
        [14, 15],
        [16, 17, 18, 19, 20],
        [21, 22, 23],
        [24],
    ],
}

# Default cat subset for S1-S ablation (industry-related only).
CAT_COLUMNS_SECTOR_PRESET = {
    'cr': ['Sector'],
    'cr2': ['Sector', 'SIC Code'],
}

# Metadata columns for Tier-2 structured collapse (sector / rating agency).
C3_METADATA_COLS = {
    'cr': {'sector': 'Sector', 'agency': 'Rating Agency Name'},
    'cr2': {'sector': 'Sector', 'agency': 'Rating Agency'},
    # No rating agency on CCR-New. Agency is a constant column and is not a model input.
    'cr_new': {'sector': 'industry_level_1', 'agency': 'rating_agency'},
}


def resolve_feature_cols(dataset_name: str, cat_columns=None):
    """Copy FEATURE_COLS; optionally restrict categorical columns."""
    base = FEATURE_COLS[dataset_name]
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in base.items()}
    if not cat_columns:
        return out
    if isinstance(cat_columns, str):
        cols = [c.strip() for c in cat_columns.split(',') if c.strip()]
    else:
        cols = list(cat_columns)
    allowed = base['cat']
    bad = [c for c in cols if c not in allowed]
    if bad:
        raise ValueError(
            f"Unknown cat column(s) {bad} for dataset '{dataset_name}'. "
            f"Allowed: {allowed}"
        )
    out['cat'] = cols
    return out


FEATURE_COLS = {
    'cr': {
        'num': ['currentRatio', 'quickRatio', 'cashRatio',
                'daysOfSalesOutstanding', 'netProfitMargin', 'pretaxProfitMargin',
                'grossProfitMargin', 'operatingProfitMargin', 'returnOnAssets',
                'returnOnCapitalEmployed', 'returnOnEquity', 'assetTurnover',
                'fixedAssetTurnover', 'debtEquityRatio', 'debtRatio',
                'effectiveTaxRate', 'freeCashFlowOperatingCashFlowRatio',
                'freeCashFlowPerShare', 'cashPerShare', 'companyEquityMultiplier',
                'ebitPerRevenue', 'enterpriseValueMultiple',
                'operatingCashFlowPerShare', 'operatingCashFlowSalesRatio',
                'payablesTurnover'],
        'cat': ['Name', 'Symbol', 'Rating Agency Name', 'Sector', 'CIK'],
        'text': ['GPT_description'],
        'label': 'binaryRating',
        'label_values': [0, 1]
    },
    'cr2': {
        'num': ['Current Ratio',
                'Long-term Debt / Capital', 'Debt/Equity Ratio', 'Gross Margin',
                'Operating Margin', 'EBIT Margin', 'EBITDA Margin',
                'Pre-Tax Profit Margin', 'Net Profit Margin', 'Asset Turnover',
                'ROE - Return On Equity', 'Return On Tangible Equity',
                'ROA - Return On Assets', 'ROI - Return On Investment',
                'Operating Cash Flow Per Share', 'Free Cash Flow Per Share'],
        'cat': ['Rating Agency', 'Corporation', 'CIK', 'SIC Code', 'Sector', 'Ticker'],
        'text': ['GPT_description'],
        'label': 'Binary Rating',
        'label_values': [0, 1]
    },
    'cr_new': {
        'num': [
            'current_ratio',
            'long_term_debt_to_capital_ratio',
            'debt_to_equity_ratio',
            'net_sales_margin',
            'operating_margin',
            'ebit_margin',
            'ebitda_margin',
            'pre_tax_profit_margin',
            'net_profit_margin',
            'total_asset_turnover',
            'return_on_equity',
            'return_on_tangible_assets',
            'return_on_total_assets',
            'return_on_invested_capital',
            'operating_cash_flow_per_share',
            'free_cash_flow_per_share',
        ],
        'cat': ['industry_level_1', 'industry_level_2'],
        'text': ['GPT_description'],
        'label': 'credit_risk_label',
        'label_values': [0, 1],
    },
}
