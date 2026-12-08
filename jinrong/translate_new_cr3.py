#!/usr/bin/env python3
"""Translate Chinese categorical fields in new_cr3 CSVs to English."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

POE_BASE_URL = "https://api.poe.com/v1"
POE_MODEL = "GPT-3.5-Turbo"

TRANSLATE_COLUMNS = (
    "industry_level_1",
    "industry_level_2",
    "industry_chain",
    "company_name",
)

INDUSTRY_LEVEL_1: dict[str, str] = {
    "交通运输": "Transportation",
    "农林牧渔": "Agriculture, Forestry, Animal Husbandry & Fishery",
    "医药生物": "Pharmaceuticals & Biotechnology",
    "商贸零售": "Trade & Retail",
    "国防军工": "National Defense & Military Industry",
    "基础化工": "Basic Chemicals",
    "家用电器": "Household Appliances",
    "建筑材料": "Building Materials",
    "建筑装饰": "Construction & Decoration",
    "房地产": "Real Estate",
    "有色金属": "Non-ferrous Metals",
    "机械设备": "Machinery & Equipment",
    "汽车": "Automobiles",
    "煤炭": "Coal",
    "电力设备": "Power Equipment",
    "电子": "Electronics",
    "石油石化": "Oil & Petrochemicals",
    "社会服务": "Social Services",
    "美容护理": "Beauty & Personal Care",
    "轻工制造": "Light Industry Manufacturing",
    "钢铁": "Steel",
    "食品饮料": "Food & Beverages",
}

INDUSTRY_LEVEL_2: dict[str, str] = {
    "一般零售": "General Retail",
    "专业工程": "Specialized Engineering",
    "专业服务": "Professional Services",
    "专用设备": "Specialized Equipment",
    "个护用品": "Personal Care Products",
    "中药Ⅱ": "Traditional Chinese Medicine II",
    "乘用车": "Passenger Vehicles",
    "休闲食品": "Snack Foods",
    "元件": "Components",
    "光伏设备": "Photovoltaic Equipment",
    "光学光电子": "Optics & Optoelectronics",
    "其他电子Ⅱ": "Other Electronics II",
    "其他电源设备Ⅱ": "Other Power Equipment II",
    "养殖业": "Livestock & Aquaculture",
    "军工电子Ⅱ": "Military Electronics II",
    "农业综合Ⅱ": "Integrated Agriculture II",
    "农产品加工": "Agricultural Product Processing",
    "农化制品": "Agrochemical Products",
    "冶钢原料": "Steelmaking Raw Materials",
    "包装印刷": "Packaging & Printing",
    "化妆品": "Cosmetics",
    "化学制品": "Chemical Products",
    "化学制药": "Chemical Pharmaceuticals",
    "化学原料": "Chemical Raw Materials",
    "化学纤维": "Chemical Fiber",
    "医疗器械": "Medical Devices",
    "医疗服务": "Medical Services",
    "医药商业": "Pharmaceutical Commerce",
    "半导体": "Semiconductors",
    "商用车": "Commercial Vehicles",
    "基础建设": "Infrastructure Construction",
    "塑料": "Plastics",
    "家居用品": "Home Furnishings",
    "家电零部件Ⅱ": "Home Appliance Components II",
    "小家电": "Small Home Appliances",
    "小金属": "Minor Metals",
    "工业金属": "Industrial Metals",
    "工程咨询服务Ⅱ": "Engineering Consulting Services II",
    "工程机械": "Construction Machinery",
    "房地产开发": "Real Estate Development",
    "房地产服务": "Real Estate Services",
    "房屋建设Ⅱ": "Housing Construction II",
    "摩托车及其他": "Motorcycles & Others",
    "教育": "Education",
    "文娱用品": "Cultural & Entertainment Products",
    "旅游及景区": "Tourism & Scenic Areas",
    "普钢": "Ordinary Steel",
    "林业Ⅱ": "Forestry II",
    "橡胶": "Rubber",
    "水泥": "Cement",
    "汽车服务": "Automotive Services",
    "汽车零部件": "Auto Parts",
    "油服工程": "Oilfield Services Engineering",
    "油气开采Ⅱ": "Oil & Gas Exploration II",
    "消费电子": "Consumer Electronics",
    "渔业": "Fishery",
    "炼化及贸易": "Refining & Trading",
    "焦炭Ⅱ": "Coke II",
    "煤炭开采": "Coal Mining",
    "物流": "Logistics",
    "特钢Ⅱ": "Special Steel II",
    "玻璃玻纤": "Glass & Fiberglass",
    "生物制品": "Biological Products",
    "电子化学品Ⅱ": "Electronic Chemicals II",
    "电池": "Batteries",
    "电网设备": "Grid Equipment",
    "白色家电": "Major Home Appliances",
    "白酒Ⅱ": "Baijiu II",
    "种植业": "Crop Farming",
    "能源金属": "Energy Metals",
    "自动化设备": "Automation Equipment",
    "航天装备Ⅱ": "Aerospace Equipment II",
    "航空机场": "Aviation & Airports",
    "航空装备Ⅱ": "Aviation Equipment II",
    "航运港口": "Shipping & Ports",
    "装修建材": "Decoration Building Materials",
    "装修装饰Ⅱ": "Decoration & Renovation II",
    "调味发酵品Ⅱ": "Seasoning & Fermented Products II",
    "贵金属": "Precious Metals",
    "贸易Ⅱ": "Trading II",
    "轨交设备Ⅱ": "Rail Transit Equipment II",
    "通用设备": "General Equipment",
    "造纸": "Papermaking",
    "金属新材料": "New Metal Materials",
    "铁路公路": "Rail & Highway",
    "非白酒": "Non-baijiu Alcoholic Beverages",
    "非金属材料Ⅱ": "Non-metallic Materials II",
    "风电设备": "Wind Power Equipment",
    "食品加工": "Food Processing",
    "饮料乳品": "Beverages & Dairy",
    "饲料": "Animal Feed",
    "黑色家电": "Consumer Electronics (TV & Audio)",
}

INDUSTRY_CHAIN: dict[str, str] = {
    "上游": "upstream",
    "中游": "midstream",
    "下游": "downstream",
}

STATIC_MAP = {**INDUSTRY_LEVEL_1, **INDUSTRY_LEVEL_2, **INDUSTRY_CHAIN}

CSV_FILES = ("master_panel.csv", "train.csv", "val.csv", "test.csv")


def load_env_file(path: Path) -> None:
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


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"No header in {path}")
        return list(reader.fieldnames), [dict(row) for row in reader]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def load_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_cache(path: Path, data: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_json_object(text: str) -> dict[str, str]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object found in response: {text[:200]!r}")
    obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object")
    return {str(k): str(v).strip() for k, v in obj.items()}


def call_poe(api_key: str, prompt: str, max_tokens: int = 4000) -> str:
    url = f"{POE_BASE_URL}/chat/completions"
    payload = {
        "model": POE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


def translate_company_batch(api_key: str, names: list[str]) -> dict[str, str]:
    prompt = (
        "Translate these Chinese A-share listed company names to English.\n"
        "Rules:\n"
        "1) Use the official English name if widely known (e.g. 立讯精密 -> Luxshare Precision).\n"
        "2) Otherwise use standard pinyin transliteration with proper capitalization "
        "(e.g. 海南高速 -> Hainan Expressway).\n"
        "3) Keep suffixes like A/B/H if present in the source name.\n"
        "4) Return ONLY a valid JSON object mapping each Chinese name to English.\n\n"
        f"{json.dumps(names, ensure_ascii=False)}"
    )
    text = call_poe(api_key, prompt)
    mapping = parse_json_object(text)
    missing = [n for n in names if n not in mapping]
    if missing:
        raise ValueError(f"Missing translations for: {missing[:5]}")
    return mapping


def collect_unique_companies(data_dir: Path) -> list[str]:
    names: set[str] = set()
    path = data_dir / "master_panel.csv"
    _, rows = read_csv(path)
    for row in rows:
        name = (row.get("company_name") or "").strip()
        if name and has_cjk(name):
            names.add(name)
    return sorted(names)


def build_translation_map(
    data_dir: Path,
    cache_path: Path,
    api_key: str | None,
    batch_size: int,
    delay: float,
) -> dict[str, str]:
    mapping = dict(STATIC_MAP)
    mapping.update(load_cache(cache_path))

    pending = [
        n for n in collect_unique_companies(data_dir)
        if n not in mapping or has_cjk(mapping.get(n, ""))
    ]
    if not pending:
        print(f"All company names already translated ({len(mapping)} cached entries).")
        return mapping

    if not api_key:
        raise SystemExit(
            "Error: company names still need translation. Set POE_API_KEY in .env "
            "or pass --api-key."
        )

    print(f"Translating {len(pending)} company names via Poe API...")
    for i in range(0, len(pending), batch_size):
        batch = pending[i : i + batch_size]
        print(f"  batch {i // batch_size + 1}/{(len(pending) + batch_size - 1) // batch_size}: "
              f"{len(batch)} names", flush=True)
        batch_map = translate_company_batch(api_key, batch)
        mapping.update(batch_map)
        save_cache(cache_path, {k: v for k, v in mapping.items() if k not in STATIC_MAP})
        if i + batch_size < len(pending) and delay > 0:
            time.sleep(delay)

    return mapping


def apply_map(data_dir: Path, mapping: dict[str, str]) -> None:
    for filename in CSV_FILES:
        path = data_dir / filename
        if not path.exists():
            continue
        fieldnames, rows = read_csv(path)
        changed = 0
        for row in rows:
            for col in TRANSLATE_COLUMNS:
                if col not in row:
                    continue
                src = (row.get(col) or "").strip()
                if not src:
                    continue
                dst = mapping.get(src, src)
                if dst != src:
                    row[col] = dst
                    changed += 1
        write_csv(path, fieldnames, rows)
        print(f"Updated {path.name}: {changed} cell(s) translated")


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate new_cr3 Chinese fields to English.")
    parser.add_argument(
        "--data-dir",
        default="new_cr3",
        help="Directory containing new_cr3 CSV files (default: new_cr3)",
    )
    parser.add_argument(
        "--cache",
        default="new_cr3/en_translation_cache.json",
        help="Cache file for company-name translations",
    )
    parser.add_argument("--api-key", default=None, help="Poe API key (default: POE_API_KEY)")
    parser.add_argument("--env-file", default=".env", help=".env file with POE_API_KEY")
    parser.add_argument("--batch-size", type=int, default=25, help="Company names per API call")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between API batches")
    parser.add_argument(
        "--apply-only",
        action="store_true",
        help="Apply existing cache/static maps without calling the API",
    )
    args = parser.parse_args()

    load_env_file(Path(args.env_file))
    data_dir = Path(args.data_dir).resolve()
    cache_path = Path(args.cache).resolve()

    if args.apply_only:
        mapping = dict(STATIC_MAP)
        mapping.update(load_cache(cache_path))
    else:
        api_key = (args.api_key or os.environ.get("POE_API_KEY") or "").strip()
        mapping = build_translation_map(data_dir, cache_path, api_key, args.batch_size, args.delay)

    missing = []
    for name in collect_unique_companies(data_dir):
        dst = mapping.get(name, name)
        if has_cjk(dst):
            missing.append(name)
    if missing:
        print(
            f"Warning: {len(missing)} company names still untranslated. "
            "Re-run without --apply-only after setting POE_API_KEY.",
            file=sys.stderr,
        )

    apply_map(data_dir, mapping)
    print("Done.")


if __name__ == "__main__":
    main()
