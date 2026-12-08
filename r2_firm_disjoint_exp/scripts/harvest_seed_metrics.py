#!/usr/bin/env python3
"""Harvest GST-CCR + baselines into seed-level metrics CSV (percent scale)."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

EXP_ROOT = Path(__file__).resolve().parents[1]
RESULTS = EXP_ROOT / "results_main"
DEFAULT_OUT = EXP_ROOT.parent / "docs" / "wilcoxon_seed_level_metrics.csv"

DL_NAME = {
    "GatedAdditiveTreeEnsembleModel": "GATE",
    "TabTransformerModel": "TabTransformer",
    "AutoIntModel": "AutoInt",
}
ML_NAME = {
    "Adaboost": "AdaBoost",
    "AdaBoost": "AdaBoost",
}


def gst_row(hist: Path, dataset: str, seed: int) -> dict | None:
    if not hist.is_file():
        return None
    df = pd.read_csv(hist)
    if "val_eval_roc_auc" not in df.columns or df.empty:
        return None
    r = df.loc[df["val_eval_roc_auc"].idxmax()]
    f1 = r.get("test_eval_f1_.5threshold", r.get("test_eval_f1", 0))
    return {
        "dataset": dataset,
        "seed": seed,
        "model": "GST-CCR",
        "ACC": float(r["test_eval_acc"]) * 100,
        "AUC": float(r["test_eval_roc_auc"]) * 100,
        "KS": float(r["test_eval_ks"]) * 100,
        "F1": float(f1) * 100,
        "Type1-ACC": float(r["test_eval_type1_acc"]) * 100,
        "Type2-ACC": float(r["test_eval_type2_acc"]) * 100,
    }


def baseline_rows(xlsx: Path, dataset: str, seed: int) -> list[dict]:
    if not xlsx.is_file():
        return []
    df = pd.read_excel(xlsx)
    rows = []
    for _, r in df.iterrows():
        raw = str(r["model"])
        name = DL_NAME.get(raw, ML_NAME.get(raw, raw))
        rows.append(
            {
                "dataset": dataset,
                "seed": int(seed),
                "model": name,
                "ACC": float(r["accuracy"]) * 100,
                "AUC": float(r["roc_auc"]) * 100,
                "KS": float(r["ks"]) * 100,
                "F1": float(r["f1"]) * 100,
                "Type1-ACC": float(r["type1_acc"]) * 100,
                "Type2-ACC": float(r["type2_acc"]) * 100,
            }
        )
    return rows


def harvest(datasets: list[str], out: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for dataset in datasets:
        ds_dir = RESULTS / dataset
        if not ds_dir.is_dir():
            continue
        for seed_dir in sorted(ds_dir.glob("seed*"), key=lambda p: int(p.name[4:])):
            seed = int(seed_dir.name.replace("seed", ""))
            gst = gst_row(seed_dir / "S1_C21" / "hist_metrics.csv", dataset, seed)
            if gst:
                rows.append(gst)
            rows.extend(baseline_rows(seed_dir / "ml_baselines.xlsx", dataset, seed))
            rows.extend(baseline_rows(seed_dir / "dl_baselines.xlsx", dataset, seed))
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["dataset", "seed", "model"]).reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out} n={len(df)}", flush=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cr,cr2")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    harvest(datasets, Path(args.out))


if __name__ == "__main__":
    main()
