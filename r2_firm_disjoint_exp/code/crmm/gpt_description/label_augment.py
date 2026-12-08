"""Rule-based label injection for existing analyst descriptions (no LLM regen)."""
from __future__ import annotations

import re
from typing import Literal, Optional

AugmentStyle = Literal['footer', 'header', 'both']

_GOOD_POOR_RE = re.compile(r'\bGood credit\b|\bPoor credit\b', re.IGNORECASE)


def credit_phrase(binary_rating: int) -> str:
    return 'Good credit' if int(binary_rating) == 1 else 'Poor credit'


def label_header_block(binary_rating: int, agency_rating: Optional[str] = None) -> str:
    credit_str = credit_phrase(binary_rating)
    lines = [
        '[Credit label reference]',
        f'Supervised credit outcome: {credit_str}',
    ]
    if agency_rating and str(agency_rating).strip() and str(agency_rating) != 'nan':
        lines.append(f'Agency rating (reference): {agency_rating}')
    lines.append(
        '(Label supplied for alignment; body sections follow standard financial analysis.)'
    )
    return '\n'.join(lines)


def label_footer_block(binary_rating: int, agency_rating: Optional[str] = None) -> str:
    """Legacy GPT-style closing sentence (no rating in section 1–4)."""
    credit_str = credit_phrase(binary_rating)
    agency = (
        f' The reference agency rating is {agency_rating}.'
        if agency_rating and str(agency_rating).strip() and str(agency_rating) != 'nan'
        else ''
    )
    return (
        '\n\n#### Credit status summary\n'
        f"In summary, the company's overall creditworthiness is consistent with "
        f'**{credit_str}**.{agency}'
    )


def augment_description(
    description: str,
    binary_rating: int,
    agency_rating: Optional[str] = None,
    style: AugmentStyle = 'both',
) -> str:
    """
    Append/prepend label cues to an existing v2 analyst description.

    Skips rows that already contain Good/Poor credit (e.g. legacy GPT text).
    """
    text = (description or '').strip()
    if not text or _GOOD_POOR_RE.search(text):
        return text

    header = label_header_block(binary_rating, agency_rating)
    footer = label_footer_block(binary_rating, agency_rating)

    if style == 'header':
        return f'{header}\n\n{text}'
    if style == 'footer':
        return f'{text}{footer}'
    # both: insert header after first line (title) if markdown title present
    lines = text.split('\n', 1)
    if lines[0].startswith('###'):
        body = lines[1] if len(lines) > 1 else ''
        return f'{lines[0]}\n\n{header}\n\n{body.lstrip()}{footer}'
    return f'{header}\n\n{text}{footer}'
