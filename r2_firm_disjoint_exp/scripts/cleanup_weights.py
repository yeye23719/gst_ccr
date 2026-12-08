#!/usr/bin/env python3
"""Delete heavy model weights after metrics are safely on disk.

Keeps: hist_metrics.csv, summary.xlsx, ml/dl baseline xlsx, small json configs,
       and results_main/c3_means/*.pt
Deletes: pytorch_model.bin, *.pth large weights, checkpoint-* dirs, HF trainer
         optimizer/scheduler states under output/.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[1]
RESULTS = EXP_ROOT / "results_main"

KEEP_NAMES = {
    "hist_metrics.csv",
    "summary.xlsx",
    "ml_baselines.xlsx",
    "dl_baselines.xlsx",
    "config.json",
    "training_arguments.json",
    "model_arguments.json",
    "data_arguments.json",
    "trainer_state.json",
}

WEIGHT_SUFFIXES = {".bin", ".pt", ".pth", ".ckpt", ".safetensors"}


def _hist_ready(path: Path, min_rows: int = 100) -> bool:
    if not path.is_file():
        return False
    with path.open() as f:
        n = sum(1 for _ in f) - 1
    return n >= min_rows


def _can_clean_gst(seed_dir: Path) -> tuple[bool, str]:
    s1 = seed_dir / "S1" / "hist_metrics.csv"
    full = seed_dir / "S1_C21" / "hist_metrics.csv"
    if not _hist_ready(s1):
        return False, f"missing/incomplete {s1}"
    if not _hist_ready(full):
        return False, f"missing/incomplete {full}"
    return True, "ok"


def _rm(path: Path, dry_run: bool) -> int:
    if not path.exists():
        return 0
    size = 0
    if path.is_file():
        size = path.stat().st_size
        print(f"  DEL FILE {path} ({size / 1e6:.1f} MB)", flush=True)
        if not dry_run:
            path.unlink()
        return size
    for p in path.rglob("*"):
        if p.is_file():
            size += p.stat().st_size
    print(f"  DEL DIR  {path} ({size / 1e6:.1f} MB)", flush=True)
    if not dry_run:
        shutil.rmtree(path)
    return size


def clean_run_dir(run_dir: Path, dry_run: bool) -> int:
    """Clean weights under S1/ or S1_C21/ while keeping metric/config files."""
    freed = 0
    if not run_dir.is_dir():
        return 0
    out = run_dir / "output"
    if out.is_dir():
        # remove checkpoint-* entirely
        for ckpt in out.glob("checkpoint-*"):
            freed += _rm(ckpt, dry_run)
        # remove heavy files in output/
        for p in list(out.iterdir()):
            if p.is_file() and (
                p.suffix in WEIGHT_SUFFIXES
                or p.name in {
                    "optimizer.pt",
                    "scheduler.pt",
                    "rng_state.pth",
                    "training_args.bin",
                }
                or p.name.endswith(".bin")
            ):
                freed += _rm(p, dry_run)
    # any stray weight files under run_dir
    for p in run_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.name in KEEP_NAMES:
            continue
        if p.suffix in WEIGHT_SUFFIXES and "c3_means" not in str(p):
            # keep nothing under run dirs
            freed += _rm(p, dry_run)
    return freed


def clean_seed(dataset: str, seed: int, dry_run: bool, force: bool = False) -> int:
    seed_dir = RESULTS / dataset / f"seed{seed}"
    if not seed_dir.is_dir():
        print(f"skip missing {seed_dir}", flush=True)
        return 0
    ok, msg = _can_clean_gst(seed_dir)
    if not ok and not force:
        print(f"REFUSE clean {seed_dir}: {msg}", flush=True)
        return 0
    print(f"clean {seed_dir} ({msg})", flush=True)
    freed = 0
    freed += clean_run_dir(seed_dir / "S1", dry_run)
    freed += clean_run_dir(seed_dir / "S1_C21", dry_run)
    # DL baselines may leave lightning checkpoints under seed dir or lightning_logs;
    # only touch obvious heavy files inside seed_dir.
    for p in seed_dir.rglob("*"):
        if p.is_file() and p.suffix in WEIGHT_SUFFIXES and p.name not in KEEP_NAMES:
            if "c3_means" in str(p):
                continue
            freed += _rm(p, dry_run)
        if p.is_dir() and p.name.startswith("checkpoint"):
            freed += _rm(p, dry_run)
    print(f"  freed ~{freed / 1e9:.2f} GB", flush=True)
    return freed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cr,cr2")
    ap.add_argument("--seeds", default="all", help="all | comma list")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.seeds.strip().lower() == "all":
        seeds = []
        for ds in datasets:
            ds_dir = RESULTS / ds
            if not ds_dir.is_dir():
                continue
            for p in sorted(ds_dir.glob("seed*")):
                seeds.append(int(p.name.replace("seed", "")))
        seeds = sorted(set(seeds))
    else:
        seeds = [int(x) for x in args.seeds.replace(",", " ").split() if x.strip()]
    total = 0
    for ds in datasets:
        for seed in seeds:
            total += clean_seed(ds, seed, args.dry_run, args.force)
    print(f"TOTAL freed ~{total / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
