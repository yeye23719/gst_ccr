#!/usr/bin/env python3
"""Expand main-protocol seeds to 20 with result-first / weight-cleanup.

For each seed (old + new):
  1) GST S1 -> c3_means -> S1_C21  (skip if hist already complete)
  2) ML baselines
  3) DL baselines
  4) harvest metrics CSV
  5) delete heavy weights (keep hist/xlsx/json/c3_means)

Designed to be run under screen/nohup so it survives logout/black screen.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

import run_main as rm  # noqa: E402
from cleanup_weights import clean_seed  # noqa: E402
from harvest_seed_metrics import harvest  # noqa: E402

# 6 existing + 14 new = 20
EXISTING_SEEDS = [0, 42, 256, 1024, 3407, 114514]
NEW_SEEDS = [1, 7, 13, 21, 77, 99, 123, 666, 777, 888, 2024, 4096, 8192, 12345]
ALL_SEEDS = EXISTING_SEEDS + NEW_SEEDS

LOG_DIR = EXP_ROOT / "logs"
STATUS_PATH = LOG_DIR / "expand_seeds_status.json"
HARVEST_OUT = EXP_ROOT.parent / "docs" / "wilcoxon_seed_level_metrics.csv"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _write_status(payload: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = _now()
    STATUS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def _seed_complete(dataset: str, seed: int) -> bool:
    seed_dir = rm.RESULTS / dataset / f"seed{seed}"
    ok_gst = rm._hist_ready(seed_dir / "S1_C21" / "hist_metrics.csv")
    ok_ml = (seed_dir / "ml_baselines.xlsx").is_file()
    ok_dl = (seed_dir / "dl_baselines.xlsx").is_file()
    return ok_gst and ok_ml and ok_dl


def run_one_seed(datasets: list[str], seed: int, dry_run: bool) -> None:
    print(f"\n===== [{_now()}] START seed={seed} datasets={datasets} =====", flush=True)
    t0 = time.time()
    # GST first (needs sequential S1 -> means -> S1_C21), then baselines
    rm.run_gst(datasets, [seed], dry_run)
    rm.run_ml(datasets, [seed], dry_run)
    rm.run_dl(datasets, [seed], dry_run)

    if not dry_run:
        harvest(datasets, HARVEST_OUT)
        for ds in datasets:
            if _seed_complete(ds, seed):
                clean_seed(ds, seed, dry_run=False)
            else:
                print(f"WARN incomplete {ds}/seed{seed}, skip cleanup", flush=True)

    print(
        f"===== [{_now()}] DONE seed={seed} elapsed={time.time() - t0:.1f}s =====",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="cr,cr2")
    ap.add_argument(
        "--seeds",
        default="new",
        help="new | all | existing | comma/space list",
    )
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument(
        "--cleanup_existing_first",
        action="store_true",
        help="Free disk by cleaning completed existing seeds before new runs",
    )
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    key = args.seeds.strip().lower()
    if key == "new":
        seeds = list(NEW_SEEDS)
    elif key == "all":
        seeds = list(ALL_SEEDS)
    elif key == "existing":
        seeds = list(EXISTING_SEEDS)
    else:
        seeds = [int(x) for x in args.seeds.replace(",", " ").split() if x.strip()]

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {
                "datasets": datasets,
                "seeds": seeds,
                "n_seeds": len(seeds),
                "results": str(rm.RESULTS),
                "harvest": str(HARVEST_OUT),
                "cleanup_existing_first": args.cleanup_existing_first,
                "dry_run": args.dry_run,
                "started_at": _now(),
            },
            indent=2,
        ),
        flush=True,
    )

    if args.cleanup_existing_first and not args.dry_run:
        print(">>> cleanup existing completed seeds first", flush=True)
        for ds in datasets:
            for seed in EXISTING_SEEDS:
                if _seed_complete(ds, seed) or rm._hist_ready(
                    rm.RESULTS / ds / f"seed{seed}" / "S1_C21" / "hist_metrics.csv"
                ):
                    clean_seed(ds, seed, dry_run=False)

    failures: list[dict] = []
    for i, seed in enumerate(seeds, 1):
        _write_status(
            {
                "phase": "running",
                "current_seed": seed,
                "index": i,
                "total": len(seeds),
                "seeds": seeds,
                "failures": failures,
            }
        )
        # skip fully done seeds
        if all(_seed_complete(ds, seed) for ds in datasets) and not args.dry_run:
            print(f"skip fully complete seed={seed}", flush=True)
            harvest(datasets, HARVEST_OUT)
            for ds in datasets:
                clean_seed(ds, seed, dry_run=False)
            continue
        try:
            run_one_seed(datasets, seed, args.dry_run)
        except Exception as exc:  # noqa: BLE001
            err = {
                "seed": seed,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "at": _now(),
            }
            failures.append(err)
            print(f"FAILED seed={seed}: {exc}", flush=True)
            traceback.print_exc()
            # continue to next seed
            continue

    if not args.dry_run:
        harvest(datasets, HARVEST_OUT)

    _write_status(
        {
            "phase": "finished",
            "current_seed": None,
            "index": len(seeds),
            "total": len(seeds),
            "seeds": seeds,
            "failures": failures,
            "finished_at": _now(),
        }
    )
    print(f"ALL DONE failures={len(failures)}", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
