#!/usr/bin/env python3
"""
Generate English credit-risk descriptions via Poe GPT-3.5-Turbo.

Supports legacy Chinese-column data (train-only by default) and new_cr3
English-column data (train/val/test with --all-splits).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Dataset schemas
# ---------------------------------------------------------------------------

LEGACY_FEATURE_COLUMNS: dict[str, str] = {
    "流动比率": "currentRatio",
    "销售净利率": "netProfitMarginOnSales",
    "营业利润": "operatingProfit",
    "营业收入": "operatingRevenue",
    "净利润": "netProfit",
    "利润总额": "totalProfit",
    "总资产净利率": "returnOnTotalAssets",
    "净资产收益率": "returnOnEquity",
    "总资产周转率": "totalAssetTurnover",
    "负债合计": "totalLiabilities",
    "股东权益合计": "totalShareholdersEquity",
    "投入资本回报率": "returnOnInvestedCapital",
    "息税前利润": "ebit",
    "息税折旧摊销前收入": "ebitda",
    "每股经营活动产生的现金流量净额": "operatingCashFlowPerShare",
    "每股企业自由现金流": "freeCashFlowPerShare",
    "非流动负债合计": "totalNonCurrentLiabilities",
    "息税前利润率": "ebitMargin",
    "息税折旧摊销前利润率": "ebitdaMargin",
    "税前利润率": "preTaxProfitMargin",
    "净利润率": "netProfitMargin",
    "债务权益比": "debtToEquityRatio",
    "长期债务资本比": "longTermDebtToCapitalRatio",
    "有形资产": "tangibleAssets",
    "平均有形资产": "averageTangibleAssets",
    "有形资产回报率": "returnOnTangibleAssets",
}

NEW_CR3_FEATURE_COLUMNS: dict[str, str] = {
    "current_ratio": "currentRatio",
    "long_term_debt_to_capital_ratio": "longTermDebtToCapitalRatio",
    "debt_to_equity_ratio": "debtEquityRatio",
    "net_sales_margin": "netSalesMargin",
    "operating_margin": "operatingMargin",
    "ebit_margin": "ebitMargin",
    "ebitda_margin": "ebitdaMargin",
    "pre_tax_profit_margin": "pretaxProfitMargin",
    "net_profit_margin": "netProfitMargin",
    "total_asset_turnover": "assetTurnover",
    "return_on_equity": "returnOnEquity",
    "return_on_tangible_assets": "returnOnTangibleAssets",
    "return_on_total_assets": "returnOnAssets",
    "return_on_invested_capital": "returnOnInvestedCapital",
    "operating_cash_flow_per_share": "operatingCashFlowPerShare",
    "free_cash_flow_per_share": "freeCashFlowPerShare",
}

SPLIT_FILENAMES = ("train.csv", "val.csv", "test.csv")


@dataclass(frozen=True)
class DatasetSchema:
    name: str
    feature_columns: dict[str, str]
    label_column: str
    year_column: str | None
    text_column: str
    status_column: str
    company_name_column: str | None = None


SCHEMAS: dict[str, DatasetSchema] = {
    "legacy": DatasetSchema(
        name="legacy",
        feature_columns=LEGACY_FEATURE_COLUMNS,
        label_column="信用风险标签",
        year_column="年份",
        text_column="generated_text_en",
        status_column="generation_status",
    ),
    "new_cr3": DatasetSchema(
        name="new_cr3",
        feature_columns=NEW_CR3_FEATURE_COLUMNS,
        label_column="credit_risk_label",
        year_column="year",
        text_column="GPT_description",
        status_column="generation_status",
        company_name_column="company_name",
    ),
}

# Backward-compatible aliases used by split helpers.
FEATURE_COLUMNS = LEGACY_FEATURE_COLUMNS
LABEL_COLUMN = SCHEMAS["legacy"].label_column
YEAR_COLUMN = SCHEMAS["legacy"].year_column or "年份"

LABEL_TO_CREDIT = {
    0: "Good credit",
    1: "Poor credit",
    "0": "Good credit",
    "1": "Poor credit",
}
DEFAULT_TRAIN_END_YEAR = 2022  # 训练 2018–2022 → 1200 条
DEFAULT_HOLDOUT_YEAR = 2023  # 验证+测试同年，从 2023 划分
DEFAULT_TRAIN_CSV = "output/split/train.csv"
DEFAULT_DATA_DIR = "data/new_cr3"

POE_BASE_URL = "https://api.poe.com/v1"
POE_MODEL = "GPT-3.5-Turbo"
PLACEHOLDER_API_KEYS = {
    "",
    "your_poe_api_key_here",
    "your-api-key-here",
    "sk-xxx",
}

PAPER_PROMPT_SUFFIX = (
    'The above is the specific financial indicator results of the company, '
    'and its rating result is "{credit_label}". You are required to do: '
    '(1) According to these data, you need to make a summary of the overall credit status of the enterprise! '
    '(2) You may cite rounded figures (e.g. 2.87 instead of 2.870621102), but do not paste long raw decimals '
    'similar to "2.324803263" when describing! '
    '(3) Pay attention to the hump form of indicator name to write apart! '
    'For example, "companyEquityMultiplier" should be "company equity multiplier". '
    '(4) Give English "a paragraph", about 200 words.'
)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"No header in {path}")
        fieldnames = list(reader.fieldnames)
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_year(row: dict[str, str]) -> int:
    raw = row.get(YEAR_COLUMN, "").strip()
    try:
        return int(float(raw))
    except ValueError as e:
        raise ValueError(f"Invalid year {raw!r} in row") from e


def stratified_sample(
    rows: list[dict[str, str]],
    pool_idx: list[int],
    label_col: str,
    n_sample: int,
    seed: int,
) -> list[int]:
    """Draw n_sample indices from pool_idx, stratified by label."""
    if n_sample >= len(pool_idx):
        return sorted(pool_idx)

    by_label: dict[str, list[int]] = defaultdict(list)
    for i in pool_idx:
        by_label[str(rows[i][label_col]).strip()].append(i)

    rng = random.Random(seed)
    chosen: list[int] = []
    pool_n = len(pool_idx)

    for label in sorted(by_label.keys()):
        indices = list(by_label[label])
        rng.shuffle(indices)
        n_take = max(1, round(n_sample * len(indices) / pool_n))
        chosen.extend(indices[:n_take])

    if len(chosen) > n_sample:
        rng.shuffle(chosen)
        chosen = chosen[:n_sample]
    elif len(chosen) < n_sample:
        rest = [i for i in pool_idx if i not in chosen]
        rng.shuffle(rest)
        chosen.extend(rest[: n_sample - len(chosen)])

    chosen.sort()
    return chosen


def stratified_split_holdout_pool(
    rows: list[dict[str, str]],
    pool_idx: list[int],
    label_col: str,
    n_val: int,
    n_test: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Assign every index in pool_idx to val or test (stratified by label)."""
    if n_val + n_test != len(pool_idx):
        raise ValueError(
            f"holdout pool size {len(pool_idx)} must equal n_val+n_test ({n_val}+{n_test})"
        )

    by_label: dict[str, list[int]] = defaultdict(list)
    for i in pool_idx:
        by_label[str(rows[i][label_col]).strip()].append(i)

    rng = random.Random(seed)
    val_idx: list[int] = []
    test_idx: list[int] = []
    pool_n = len(pool_idx)
    holdout_ratio = n_val + n_test

    for label, indices in sorted(by_label.items()):
        indices = list(indices)
        rng.shuffle(indices)
        n = len(indices)
        n_test_l = max(0, round(n * n_test / holdout_ratio))
        n_val_l = n - n_test_l
        test_idx.extend(indices[:n_test_l])
        val_idx.extend(indices[n_test_l:])

    # Fix rounding drift
    if len(val_idx) + len(test_idx) != pool_n:
        combined = val_idx + test_idx
        rng.shuffle(combined)
        val_idx = combined[:n_val]
        test_idx = combined[n_val:]

    if len(val_idx) != n_val or len(test_idx) != n_test:
        combined = val_idx + test_idx
        rng.shuffle(combined)
        val_idx = sorted(combined[:n_val])
        test_idx = sorted(combined[n_val:])

    val_idx.sort()
    test_idx.sort()
    return val_idx, test_idx


def resolve_temporal_ratios(
    n_total: int,
    holdout_size: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[int, int, int, str]:
    """Pick 8:1:1 or fall back to 7:1:2 if holdout year cannot fit val+test."""
    n_val_811 = max(1, round(n_total * val_ratio))
    n_test_811 = max(1, round(n_total * test_ratio))
    if n_val_811 + n_test_811 <= holdout_size:
        return n_total - holdout_size, n_val_811, n_test_811, "8:1:1"

    n_val_712 = max(1, round(n_total * 0.1))
    n_test_712 = max(1, round(n_total * 0.2))
    if n_val_712 + n_test_712 <= holdout_size:
        return n_total - holdout_size, n_val_712, n_test_712, "7:1:2"

    raise ValueError(
        f"Holdout year has only {holdout_size} samples; need at least "
        f"{n_val_811 + n_test_811} for 8:1:1 or {n_val_712 + n_test_712} for 7:1:2. "
        "Adjust --holdout-year or ratios."
    )


def temporal_split(
    rows: list[dict[str, str]],
    label_col: str,
    train_end_year: int,
    holdout_year: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], list[int], dict[str, Any]]:
    """
    Train = years <= train_end_year; val & test both from holdout_year only.
    Default: train 2018–2022 (1200), val+test from 2023 (300) as 8:1:1 → 150/150.
    Uses all 1500 rows when holdout splits exactly.
    """
    if train_end_year >= holdout_year:
        raise ValueError(
            f"train_end_year ({train_end_year}) must be < holdout_year ({holdout_year})"
        )

    train_idx: list[int] = []
    holdout_idx: list[int] = []
    skipped: list[int] = []

    for i, row in enumerate(rows):
        year = parse_year(row)
        if year <= train_end_year:
            train_idx.append(i)
        elif year == holdout_year:
            holdout_idx.append(i)
        else:
            skipped.append(i)

    if not train_idx:
        raise ValueError(f"No training samples with year <= {train_end_year}")
    if not holdout_idx:
        raise ValueError(f"No holdout samples for holdout_year={holdout_year}")
    if skipped:
        raise ValueError(
            f"{len(skipped)} rows not in train or holdout year "
            f"(train<={train_end_year}, holdout={holdout_year})"
        )

    n_train, n_val, n_test, ratio_label = resolve_temporal_ratios(
        len(rows),
        len(holdout_idx),
        train_ratio,
        val_ratio,
        test_ratio,
    )

    if len(train_idx) != n_train:
        raise ValueError(
            f"Train size {len(train_idx)} != expected {n_train} for {ratio_label}; "
            "change --train-end-year"
        )

    val_idx, test_idx = stratified_split_holdout_pool(
        rows, holdout_idx, label_col, n_val, n_test, seed
    )

    train_idx.sort()

    info = {
        "split_mode": "temporal",
        "ratio_label": ratio_label,
        "train_end_year": train_end_year,
        "holdout_year": holdout_year,
        "val_test_same_year": True,
        "train_year_range": [
            min(parse_year(rows[i]) for i in train_idx),
            max(parse_year(rows[i]) for i in train_idx),
        ],
        "uses_all_rows": len(train_idx) + len(val_idx) + len(test_idx) == len(rows),
    }
    return train_idx, val_idx, test_idx, info


def stratified_split_three_way(
    rows: list[dict[str, str]],
    label_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], list[int]]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    by_label: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_label[str(row[label_col]).strip()].append(i)

    rng = random.Random(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for label, indices in sorted(by_label.items()):
        indices = list(indices)
        rng.shuffle(indices)
        n = len(indices)
        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio))
        if n_test + n_val >= n:
            n_test = max(1, n // 10)
            n_val = max(1, (n - n_test) // 2)
        test_idx.extend(indices[:n_test])
        val_idx.extend(indices[n_test : n_test + n_val])
        train_idx.extend(indices[n_test + n_val :])

    train_idx.sort()
    val_idx.sort()
    test_idx.sort()
    return train_idx, val_idx, test_idx


def ordered_split(
    n: int,
    val_frac_of_prefix: float,
    test_ratio: float,
) -> tuple[list[int], list[int], list[int], dict[str, Any]]:
    """
    Split by original CSV row order (index 0 .. n-1, no shuffle).

    - test: last ``test_ratio`` of rows
    - prefix (all rows before test): train + val region
    - val: first ``val_frac_of_prefix`` of prefix (default 10% of prefix)
    - train: rest of prefix
    """
    if not 0 < val_frac_of_prefix < 1:
        raise ValueError("val_frac_of_prefix must be between 0 and 1")
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")
    if val_frac_of_prefix + test_ratio >= 1:
        raise ValueError("val_frac_of_prefix + test_ratio must be < 1")

    n_test = max(1, round(n * test_ratio))
    n_prefix = n - n_test
    n_val = max(1, round(n_prefix * val_frac_of_prefix))
    n_train = n_prefix - n_val
    if n_train < 1:
        raise ValueError("Not enough rows for train after val/test assignment")

    val_idx = list(range(0, n_val))
    train_idx = list(range(n_val, n_prefix))
    test_idx = list(range(n_prefix, n))

    return train_idx, val_idx, test_idx, {
        "split_mode": "ordered",
        "val_frac_of_prefix": val_frac_of_prefix,
        "test_ratio": test_ratio,
        "row_order": "csv_original",
        "val_row_range": [0, n_val - 1],
        "train_row_range": [n_val, n_prefix - 1],
        "test_row_range": [n_prefix, n - 1],
        "uses_all_rows": len(train_idx) + len(val_idx) + len(test_idx) == n,
    }


def format_metric_value(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return "N/A"
    try:
        v = float(raw)
        if v == int(v) and abs(v) < 1e15:
            return str(int(v)) if abs(v) >= 1 else str(v)
        return f"{v:.6g}"
    except ValueError:
        return raw


def get_schema(name: str) -> DatasetSchema:
    try:
        return SCHEMAS[name]
    except KeyError as e:
        valid = ", ".join(sorted(SCHEMAS))
        raise ValueError(f"Unknown schema {name!r}; choose from: {valid}") from e


def format_prompt_date(row: dict[str, str], schema: DatasetSchema) -> str | None:
    if not schema.year_column:
        return None
    raw = row.get(schema.year_column, "").strip()
    if not raw:
        return None
    try:
        return f"1/1/{int(float(raw))}"
    except ValueError:
        return raw


def build_prompt(row: dict[str, str], schema: DatasetSchema) -> str:
    label_raw = row[schema.label_column].strip()
    try:
        label_key = int(float(label_raw))
    except ValueError:
        label_key = label_raw

    parts = [f"binaryRating: {label_key}"]
    if schema.company_name_column:
        name = row.get(schema.company_name_column, "").strip()
        if name:
            parts.append(f"Name: {name}")

    date_str = format_prompt_date(row, schema)
    if date_str:
        parts.append(f"Date: {date_str}")

    for col, prompt_key in schema.feature_columns.items():
        val = format_metric_value(row.get(col, ""))
        parts.append(f"{prompt_key}: {val}")

    credit = LABEL_TO_CREDIT.get(label_key, LABEL_TO_CREDIT.get(str(label_key), "unknown credit"))
    return ", ".join(parts) + " " + PAPER_PROMPT_SUFFIX.format(credit_label=credit)


def load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"completed": {}, "daily": {}}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE lines into os.environ (does not override existing vars)."""
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def today_key() -> str:
    return date.today().isoformat()


def daily_count(checkpoint: dict[str, Any]) -> int:
    return int(checkpoint.get("daily", {}).get(today_key(), 0))


def bump_daily(checkpoint: dict[str, Any]) -> None:
    daily = checkpoint.setdefault("daily", {})
    daily[today_key()] = int(daily.get(today_key(), 0)) + 1


# ---------------------------------------------------------------------------
# Poe API (OpenAI-compatible REST, stdlib only)
# ---------------------------------------------------------------------------


def validate_api_key(api_key: str | None) -> str:
    key = (api_key or "").strip()
    if not key or key in PLACEHOLDER_API_KEYS:
        raise SystemExit(
            "Error: set a real POE_API_KEY in .env or pass --api-key "
            "(get one at https://poe.com/api_key)"
        )
    return key


def check_api_reachable(timeout: float = 8.0) -> None:
    """Fail fast when Poe API is unreachable (common on restricted networks)."""
    url = f"{POE_BASE_URL}/chat/completions"
    req = urllib.request.Request(
        url,
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read(64)
    except urllib.error.HTTPError:
        # Auth/body errors still mean the host is reachable.
        return
    except Exception as e:
        raise SystemExit(
            "Error: cannot reach Poe API at https://api.poe.com from this machine.\n"
            f"Network check failed: {e}\n"
            "This AutoDL server can access domestic sites but not foreign APIs. "
            "Try one of:\n"
            "  1) Run generation on your local machine (with VPN if needed)\n"
            "  2) Configure an HTTP proxy for outbound access\n"
            "  3) Switch to an API provider reachable from this server"
        ) from e


def generate_one(api_key: str, prompt: str, max_tokens: int, temperature: float) -> str:
    url = f"{POE_BASE_URL}/chat/completions"
    payload = {
        "model": POE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e

    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected API response: {body}") from e
    if not content:
        raise RuntimeError("Empty response from Poe API")
    return content.strip()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def _rows_for_indices(
    rows: list[dict[str, str]], indices: list[int], split_name: str
) -> list[dict[str, str]]:
    out = []
    for i in indices:
        r = dict(rows[i])
        r["split"] = split_name
        r["row_id"] = str(i)
        out.append(r)
    return out


def prepare_splits(
    input_path: Path,
    output_dir: Path,
    split_mode: str,
    train_end_year: int,
    holdout_year: int,
    val_frac_of_prefix: float,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[str], list[dict[str, str]], list[int], list[int], list[int]]:
    fieldnames, rows = read_csv(input_path)

    missing = [c for c in FEATURE_COLUMNS if c not in fieldnames]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    if LABEL_COLUMN not in fieldnames:
        raise ValueError(f"Missing label column: {LABEL_COLUMN}")

    split_info: dict[str, Any]
    if split_mode == "ordered":
        train_idx, val_idx, test_idx, split_info = ordered_split(
            len(rows), val_frac_of_prefix, test_ratio
        )
    elif split_mode == "temporal":
        if YEAR_COLUMN not in fieldnames:
            raise ValueError(f"Missing year column: {YEAR_COLUMN}")
        train_idx, val_idx, test_idx, split_info = temporal_split(
            rows,
            LABEL_COLUMN,
            train_end_year,
            holdout_year,
            train_ratio,
            val_ratio,
            test_ratio,
            seed,
        )
    elif split_mode == "random":
        train_idx, val_idx, test_idx = stratified_split_three_way(
            rows, LABEL_COLUMN, train_ratio, val_ratio, test_ratio, seed
        )
        split_info = {"split_mode": "random"}
    else:
        raise ValueError(f"Unknown split_mode: {split_mode!r}")

    split_dir = output_dir / "split"
    out_fields = fieldnames + ["split", "row_id"]

    write_csv(split_dir / "train.csv", out_fields, _rows_for_indices(rows, train_idx, "train"))
    write_csv(split_dir / "val.csv", out_fields, _rows_for_indices(rows, val_idx, "val"))
    write_csv(split_dir / "test.csv", out_fields, _rows_for_indices(rows, test_idx, "test"))

    meta = {
        "input": str(input_path),
        "total_rows": len(rows),
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "test_size": len(test_idx),
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
        **split_info,
    }
    with (split_dir / "split_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return fieldnames, rows, train_idx, val_idx, test_idx


def load_split_csv(path: Path, schema: DatasetSchema) -> tuple[list[str], list[dict[str, str]]]:
    """Load a split CSV and validate schema-specific columns."""
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    fieldnames, rows = read_csv(path)
    if "row_id" not in fieldnames:
        raise ValueError(f"{path} must contain a row_id column")

    missing = [c for c in schema.feature_columns if c not in fieldnames]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    if schema.label_column not in fieldnames:
        raise ValueError(f"{path} missing label column: {schema.label_column}")

    for i, row in enumerate(rows):
        rid = str(row["row_id"]).strip()
        if not rid:
            raise ValueError(f"Empty row_id at {path} line {i + 2}")

    return fieldnames, rows


def load_train_csv(train_path: Path, schema: DatasetSchema | None = None) -> tuple[list[str], list[dict[str, str]]]:
    """Load the training split CSV for text generation."""
    schema = schema or SCHEMAS["legacy"]
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training split not found: {train_path}\n"
            "Run first: python generate_text.py --split-only"
        )
    return load_split_csv(train_path, schema)


def resolve_generation_files(args: argparse.Namespace) -> list[Path]:
    """Resolve which CSV files to generate text for."""
    if args.all_splits:
        data_dir = Path(args.data_dir).resolve()
        files = [data_dir / name for name in SPLIT_FILENAMES]
        missing = [str(p) for p in files if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"--all-splits expects train/val/test under {data_dir}; missing: {missing}"
            )
        return files

    return [Path(args.train_csv).resolve()]


def output_path_for_split(
    source_path: Path,
    output_dir: Path,
    in_place: bool,
) -> Path:
    if in_place:
        return source_path
    return output_dir / source_path.name


def run_generation(args: argparse.Namespace) -> None:
    load_env_file(Path(args.env_file))
    api_key = validate_api_key(args.api_key or os.environ.get("POE_API_KEY"))
    check_api_reachable()

    schema = get_schema(args.schema)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        input_paths = resolve_generation_files(args)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    split_datasets: list[tuple[Path, list[str], list[dict[str, str]]]] = []
    row_by_id: dict[str, dict[str, str]] = {}
    total_rows = 0
    for path in input_paths:
        fieldnames, rows = load_split_csv(path, schema)
        split_datasets.append((path, fieldnames, rows))
        total_rows += len(rows)
        for row in rows:
            rid = str(row["row_id"]).strip()
            row_by_id.setdefault(rid, row)

    unique_ids = len(row_by_id)
    if unique_ids != total_rows:
        print(
            f"Note: {total_rows - unique_ids} duplicate row_id rows will reuse "
            f"the same generated text."
        )
    split_summary = ", ".join(f"{p.name}={len(rows)}" for p, _, rows in split_datasets)
    print(f"Loaded {total_rows} rows ({split_summary}) using schema={schema.name}")

    checkpoint_path = output_dir / "checkpoint.json"
    failed_path = output_dir / "failed.jsonl"
    checkpoint = load_checkpoint(checkpoint_path)
    completed: dict[str, str] = checkpoint.setdefault("completed", {})

    queue = [rid for rid in row_by_id if rid not in completed]
    if args.limit is not None:
        queue = queue[: args.limit]

    if not queue:
        print("All requested samples already have generated text.")
    else:
        processed_today = daily_count(checkpoint)
        remaining_today = max(0, args.max_per_day - processed_today)

        if remaining_today == 0:
            print(
                f"Daily limit reached ({args.max_per_day} requests today). "
                "Run again tomorrow or increase --max-per-day."
            )
        else:
            if len(queue) > remaining_today:
                print(
                    f"Will process {remaining_today}/{len(queue)} samples today "
                    f"(daily cap --max-per-day={args.max_per_day})."
                )
                queue = queue[:remaining_today]

            for n, row_id in enumerate(queue, 1):
                row = row_by_id[row_id]
                prompt = build_prompt(row, schema)
                print(f"[{n}/{len(queue)}] row_id={row_id} calling Poe API...", flush=True)
                success = False
                last_err = ""

                for attempt in range(1, args.retries + 1):
                    try:
                        text = generate_one(
                            api_key, prompt, args.max_tokens, args.temperature
                        )
                        completed[row_id] = text
                        bump_daily(checkpoint)
                        save_checkpoint(checkpoint_path, checkpoint)
                        success = True
                        print(f"[{n}/{len(queue)}] row_id={row_id} OK ({len(text)} chars)")
                        break
                    except Exception as e:
                        last_err = str(e)
                        print(
                            f"[{n}/{len(queue)}] row_id={row_id} "
                            f"attempt {attempt}/{args.retries} failed: {e}",
                            file=sys.stderr,
                        )
                        if attempt < args.retries:
                            time.sleep(args.retry_delay * attempt)

                if not success:
                    with failed_path.open("a", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {"row_id": row_id, "error": last_err},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                if n < len(queue) and args.delay > 0:
                    time.sleep(args.delay)

    total_done = 0
    for source_path, fieldnames, rows in split_datasets:
        skip_cols = {schema.text_column, schema.status_column}
        base_fieldnames = [c for c in fieldnames if c not in skip_cols]
        out_fieldnames = base_fieldnames + [schema.text_column, schema.status_column]

        split_out = []
        for row in rows:
            r = {k: row[k] for k in base_fieldnames if k in row}
            rid = str(row["row_id"]).strip()
            r[schema.text_column] = completed.get(rid, row.get(schema.text_column, ""))
            r[schema.status_column] = "done" if rid in completed else "pending"
            split_out.append(r)

        out_path = output_path_for_split(source_path, output_dir, args.in_place)
        write_csv(out_path, out_fieldnames, split_out)
        done_count = sum(1 for r in split_out if r[schema.status_column] == "done")
        total_done += done_count
        print(f"Wrote {out_path} ({done_count}/{len(rows)} with generated text)")

    print(f"Finished: {total_done}/{total_rows} rows with generated text "
          f"({len(completed)}/{unique_ids} unique row_id)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate credit-risk text via Poe GPT-3.5-Turbo."
    )
    parser.add_argument(
        "--schema",
        choices=sorted(SCHEMAS),
        default="legacy",
        help="Dataset column schema (default: legacy)",
    )
    parser.add_argument(
        "--input",
        default="new_data.csv",
        help="Full dataset for --split-only (default: new_data.csv)",
    )
    parser.add_argument(
        "--train-csv",
        default=DEFAULT_TRAIN_CSV,
        help="Single split CSV for text generation (default: output/split/train.csv)",
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="Directory with train/val/test CSVs for --all-splits (default: data/new_cr3)",
    )
    parser.add_argument(
        "--all-splits",
        action="store_true",
        help="Generate text for train.csv, val.csv, and test.csv under --data-dir",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Write generated text back into the source CSV files",
    )
    parser.add_argument(
        "--split-only",
        action="store_true",
        help="Only split new_data.csv → output/split/ (no API, no text generation)",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Output directory for checkpoint and non in-place CSVs (default: output)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Poe API key (default: POE_API_KEY env or .env file)",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Optional .env file with POE_API_KEY (default: .env)",
    )
    parser.add_argument(
        "--split-mode",
        choices=["ordered", "temporal", "random"],
        default="ordered",
        help="ordered: CSV order, val=first 10%% of prefix; temporal/random (default: ordered)",
    )
    parser.add_argument(
        "--val-frac-of-prefix",
        type=float,
        default=0.1,
        help="Ordered split: val = first this fraction of prefix before test (default: 0.1)",
    )
    parser.add_argument(
        "--train-end-year",
        type=int,
        default=DEFAULT_TRAIN_END_YEAR,
        help="Temporal: years <= this → train (default: 2022 → 1200 rows)",
    )
    parser.add_argument(
        "--holdout-year",
        type=int,
        default=DEFAULT_HOLDOUT_YEAR,
        help="Temporal: val+test same year (default: 2023)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Target train ratio; random split or temporal check (default: 0.8)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation set ratio, stratified (default: 0.1)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Test set ratio, stratified (default: 0.1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split (default: 42)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max samples to generate this run (e.g. 20 for pilot)",
    )
    parser.add_argument(
        "--max-per-day",
        type=int,
        default=80,
        help="Max API calls per calendar day (Lite ~10k points; default: 80)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=400,
        help="Max completion tokens (default: 400)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds between API calls (default: 1.0)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Retries per sample (default: 3)",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=5.0,
        help="Base seconds between retries (default: 5.0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview one prompt from the target CSV(s) (no API calls)",
    )
    args = parser.parse_args()

    if args.schema == "new_cr3" and not args.split_only and not args.dry_run:
        if args.output_dir == "output":
            args.output_dir = args.data_dir
        if not args.in_place:
            args.in_place = True

    load_env_file(Path(args.env_file))
    output_dir = Path(args.output_dir).resolve()
    schema = get_schema(args.schema)

    if args.split_only:
        if args.schema != "legacy":
            print("Error: --split-only currently supports only --schema legacy", file=sys.stderr)
            sys.exit(1)
        input_path = Path(args.input).resolve()
        fieldnames, rows, train_idx, val_idx, test_idx = prepare_splits(
            input_path,
            output_dir,
            args.split_mode,
            args.train_end_year,
            args.holdout_year,
            args.val_frac_of_prefix,
            args.train_ratio,
            args.val_ratio,
            args.test_ratio,
            args.seed,
        )
        print(
            f"Split saved under {output_dir / 'split'}: "
            f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
        )
        print(f"Generate text from: {output_dir / 'split' / 'train.csv'}")
        return

    if args.dry_run:
        try:
            input_paths = resolve_generation_files(args)
        except FileNotFoundError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

        first_path = input_paths[0]
        _, rows = load_split_csv(first_path, schema)
        total_rows = 0
        for path in input_paths:
            _, split_rows = load_split_csv(path, schema)
            total_rows += len(split_rows)

        print(f"--- Sample prompt ({first_path}, first row) ---")
        print(build_prompt(rows[0], schema))
        if args.all_splits:
            print(
                f"\nDry run OK. {total_rows} rows across "
                f"{len(input_paths)} splits ({', '.join(p.name for p in input_paths)})."
            )
        else:
            print(f"\nDry run OK. {len(rows)} rows in {first_path.name}.")
        return

    run_generation(args)


if __name__ == "__main__":
    main()
