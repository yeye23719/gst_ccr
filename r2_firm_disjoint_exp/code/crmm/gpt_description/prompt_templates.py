"""
GPT description prompts for CMML contrastive alignment.

v2 (analyst): structured credit-risk analysis aligned with S1 NUM_FEATURE_GROUPS;
  no rating labels in prompt; Sector/SIC in company context only.

v1 (legacy): original summary-style prompt with Good/Poor credit in instructions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from crmm.dataset.data_info import FEATURE_COLS, NUM_FEATURE_GROUPS

PROMPT_VERSION_V2 = 'v2_analyst'
PROMPT_VERSION_LEGACY = 'legacy_summary'

# Block titles aligned with NUM_FEATURE_GROUPS indices (see data_info.py).
CR_NUM_BLOCKS: List[Tuple[str, str]] = [
    ('G0 — Liquidity', 'Short-term liquidity ratios'),
    ('G1 — Profitability and receivables', 'Profit margins and days sales outstanding'),
    ('G2 — Returns, turnover, and leverage', 'ROA/ROCE/ROE, asset turnover, debt-to-equity'),
    ('G3 — Debt burden and tax', 'Debt ratio and effective tax rate; flag debt ratio > 1'),
    ('G4 — Cash flow and equity structure', 'FCF, cash per share, equity multiplier, EBIT margin'),
    ('G5 — Valuation and operating cash flow', 'EV multiple and operating cash flow metrics'),
    ('G6 — Payables turnover', 'Payables turnover and working-capital pressure'),
]

CR2_NUM_BLOCKS: List[Tuple[str, str]] = [
    ('G0 — Liquidity', 'Current ratio'),
    ('G1 — Capital structure', 'Long-term debt to capital and debt-to-equity'),
    ('G2 — Profitability margins', 'Gross through net margins, EBIT and EBITDA margins'),
    ('G3 — Operating efficiency', 'Asset turnover'),
    ('G4 — Return metrics', 'ROE, ROTE, ROA, ROI'),
    ('G5 — Cash flow', 'Operating and free cash flow per share'),
]

ANALYST_OUTPUT_INSTRUCTIONS = """[Output requirements]
Write one professional English analysis of about 200 words.
Use exactly these four section headings (in this order):
1. Profitability Analysis
2. Solvency and Capital Structure Analysis
3. Operating Efficiency Analysis
4. Integrated Risk Assessment

Rules:
- Base every statement only on the metrics provided; be objective and rigorous.
- You may cite rounded figures (2–4 decimal places); do not paste long raw floats.
- Spell camelCase metric names in plain English when first mentioned.
- In section 2, explicitly flag anomalies (e.g., debt ratio > 1, negative ROE, negative debt-to-equity).
- In section 4, synthesize cross-section risks and strengths using relationships across blocks.
- Do NOT state or imply any final credit rating, investment grade, "good/poor credit", or binary label.
- Do NOT mention rating agencies, CIK, ticker symbols, or internal IDs."""


def _round_metric(value: Any, decimals: int = 4) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), decimals)
    return value


def _format_block_lines(row, columns: List[str]) -> List[str]:
    lines = []
    for col in columns:
        val = _round_metric(row[col])
        lines.append(f'  {col}: {val}')
    return lines


def _format_grouped_metrics(dataset: str, row) -> str:
    num_cols = FEATURE_COLS[dataset]['num']
    groups = NUM_FEATURE_GROUPS[dataset]
    block_meta = CR_NUM_BLOCKS if dataset == 'cr' else CR2_NUM_BLOCKS
    parts = ['[Financial metrics — grouped for analysis]']
    for gi, indices in enumerate(groups):
        title, hint = block_meta[gi]
        cols = [num_cols[i] for i in indices]
        parts.append(f'\n[{title}] ({hint})')
        parts.extend(_format_block_lines(row, cols))
    return '\n'.join(parts)


def format_company_context(dataset: str, row) -> str:
    if dataset == 'cr':
        return (
            '[Company context]\n'
            f'  Name: {row["Name"]}\n'
            f'  Date: {row["Date"]}\n'
            f'  Sector: {row["Sector"]}'
        )
    if dataset == 'cr2':
        return (
            '[Company context]\n'
            f'  Corporation: {row["Corporation"]}\n'
            f'  Rating Date: {row["Rating Date"]}\n'
            f'  Sector: {row["Sector"]}\n'
            f'  SIC Code: {row["SIC Code"]}'
        )
    raise ValueError(f'Unknown dataset: {dataset}')


def build_prompt_v2_analyst(dataset: str, row) -> str:
    """Full user message for Poe / GPT generation (v2)."""
    role = (
        '[Role]\n'
        'You are a senior credit risk analyst.'
    )
    task = (
        '[Task]\n'
        'Using ONLY the company context and financial metrics below, '
        'produce an objective credit risk analysis. '
        'Do not assign or mention any final credit rating or label.'
    )
    sections = (
        '[Analysis guide — map blocks to sections]\n'
        'Section 1 (Profitability): use blocks on profit margins and return metrics.\n'
        'Section 2 (Solvency and capital structure): use liquidity and leverage/debt blocks; flag anomalies.\n'
        'Section 3 (Operating efficiency): use turnover, days outstanding, and payables blocks.\n'
        'Section 4 (Integrated risk): cross-block synthesis; no rating conclusion.'
    )
    if dataset == 'cr2':
        sections = (
            '[Analysis guide — map blocks to sections]\n'
            'Section 1: G2 profitability margins and G4 return metrics.\n'
            'Section 2: G0 liquidity and G1 capital structure.\n'
            'Section 3: G3 asset turnover.\n'
            'Section 4: cross-block synthesis; no rating conclusion.'
        )

    return '\n\n'.join([
        role,
        task,
        format_company_context(dataset, row),
        _format_grouped_metrics(dataset, row),
        sections,
        ANALYST_OUTPUT_INSTRUCTIONS,
    ])


def build_prompt_legacy_summary(dataset: str, row, label: int) -> str:
    """Original flat key-value + Good/Poor credit summary prompt."""
    credit_str = 'Good credit' if label == 1 else 'Poor credit'
    if dataset == 'cr':
        num_cols = [c for c in FEATURE_COLS['cr']['num']]
        prefix_cols = ['Name', 'Date'] + num_cols
    else:
        num_cols = [c for c in FEATURE_COLS['cr2']['num']]
        prefix_cols = ['Corporation', 'Rating Date'] + num_cols
    pairs = ', '.join(f'{k}: {_round_metric(row[k])}' for k in prefix_cols if k in row.index)
    template = (
        'The above is the specific financial indicator results of the company, '
        f'and its rating result is "{credit_str}". You are required to do: '
        '(1) According to these data, you need to make a summary of the overall credit status of the enterprise! '
        '(2) Try to avoid specific values similar to "2.324803263" when describing! '
    )
    if dataset == 'cr':
        template += (
            '(3) Pay attention to the hump form of indicator name to write apart! '
            'For example, "companyEquityMultiplier" should be "company equity multiplier". '
        )
    template += '(4) Give English "a paragraph", about 200 words.'
    return pairs + ' ' + template


def get_generation_row(dataset: str, row, version: str = PROMPT_VERSION_V2):
    """Row fields needed to build prompt (no label for v2)."""
    if version == PROMPT_VERSION_V2:
        if dataset == 'cr':
            cols = ['Name', 'Date', 'Sector'] + FEATURE_COLS['cr']['num']
        elif dataset == 'cr2':
            cols = ['Corporation', 'Rating Date', 'Sector', 'SIC Code'] + FEATURE_COLS['cr2']['num']
        else:
            raise ValueError(dataset)
        return row[cols]

    if version == PROMPT_VERSION_LEGACY:
        if dataset == 'cr':
            cols = ['binaryRating', 'Name', 'Date'] + FEATURE_COLS['cr']['num']
        elif dataset == 'cr2':
            cols = ['Corporation', 'Rating Date', 'Binary Rating'] + FEATURE_COLS['cr2']['num']
        else:
            raise ValueError(dataset)
        return row[cols]

    raise ValueError(f'Unknown prompt version: {version}')


def build_generation_prompt(
    dataset: str,
    row,
    version: str = PROMPT_VERSION_V2,
    label: int | None = None,
) -> str:
    if version == PROMPT_VERSION_V2:
        # Use full row for company + metrics (label not passed to LLM).
        return build_prompt_v2_analyst(dataset, row)
    if version == PROMPT_VERSION_LEGACY:
        if label is None:
            label = int(row['binaryRating'] if dataset == 'cr' else row['Binary Rating'])
        sub = get_generation_row(dataset, row, version)
        return build_prompt_legacy_summary(dataset, sub, label)
    raise ValueError(f'Unknown prompt version: {version}')
