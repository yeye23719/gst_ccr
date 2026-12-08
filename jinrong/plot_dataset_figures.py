#!/usr/bin/env python3
"""Generate paper figures for CCR-CN dataset description."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent / "figures"
META_COLS = [
    "year", "ticker", "credit_risk_label", "split",
]

# Paper styling
COLORS = {
    "good": "#4C72B0",      # investment grade (0)
    "poor": "#DD8452",      # non-investment grade (1)
    "train": "#55A868",
    "val": "#8172B3",
    "test": "#C44E52",
}


def setup_chinese_font() -> None:
    candidates = ["Microsoft YaHei", "SimHei", "SimSun", "KaiTi"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })


def load_splits() -> dict[str, list[dict[str, str]]]:
    splits: dict[str, list[dict[str, str]]] = {}
    for fname in ("train.csv", "val.csv", "test.csv"):
        path = DATA_DIR / fname
        rows: list[dict[str, str]] = []
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rows.append({k: row[k] for k in META_COLS if k in row})
        splits[fname.replace(".csv", "")] = rows
    return splits


def count_labels(rows: list[dict[str, str]]) -> tuple[int, int]:
    c = Counter(r["credit_risk_label"] for r in rows)
    return c.get("0", 0), c.get("1", 0)


def plot_sample_scale(splits: dict[str, list[dict[str, str]]]) -> None:
    names = ["训练集\n(2018–2022)", "验证集\n(2018–2022)", "测试集\n(2023)"]
    keys = ["train", "val", "test"]
    sizes = [len(splits[k]) for k in keys]
    colors = [COLORS["train"], COLORS["val"], COLORS["test"]]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, sizes, color=colors, edgecolor="white", linewidth=0.8, width=0.55)
    for bar, n in zip(bars, sizes):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 40,
            str(n),
            ha="center", va="bottom", fontsize=12, fontweight="bold",
        )

    ax.set_ylabel("样本数量")
    ax.set_ylim(0, max(sizes) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_1_sample_scale.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig4_1_sample_scale.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_label_distribution(splits: dict[str, list[dict[str, str]]]) -> None:
    keys = ["train", "val", "test"]
    labels_x = ["训练集\n(2018–2022)", "验证集\n(2018–2022)", "测试集\n(2023)"]
    good = []
    poor = []
    ratios = []
    for k in keys:
        g, p = count_labels(splits[k])
        good.append(g)
        poor.append(p)
        ratios.append(p / g if g else 0)

    x = np.arange(len(keys))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: stacked / grouped counts
    ax = axes[0]
    b1 = ax.bar(x - width / 2, good, width, label="投资级 (0)", color=COLORS["good"])
    b2 = ax.bar(x + width / 2, poor, width, label="非投资级 (1)", color=COLORS["poor"])
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 15,
                        str(int(h)), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x)
    ax.set_ylabel("样本数量")
    ax.set_title("(a) 各划分正负样本数量")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: ratio comparison (distribution shift)
    ax = axes[1]
    bar_colors = [COLORS["train"], COLORS["val"], COLORS["test"]]
    bars = ax.bar(labels_x, ratios, color=bar_colors, edgecolor="white", width=0.55)
    for bar, r in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{r:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.axhline(ratios[0], color=COLORS["train"], linestyle="--", alpha=0.5, linewidth=1)
    ax.set_ylabel("非投资级 / 投资级 比值")
    ax.set_title("(b) 类别不平衡程度（跨期对比）")
    ax.set_ylim(0, max(ratios) * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_2_label_distribution.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig4_2_label_distribution.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_year_distribution(splits: dict[str, list[dict[str, str]]]) -> None:
    all_rows = splits["train"] + splits["val"] + splits["test"]
    year_split: dict[int, dict[str, int]] = {}
    for r in all_rows:
        y = int(r["year"])
        sp = r.get("split", "")
        if y not in year_split:
            year_split[y] = {"train": 0, "val": 0, "test": 0}
        if sp in year_split[y]:
            year_split[y][sp] += 1

    years = sorted(year_split.keys())
    train_vals = [year_split[y]["train"] for y in years]
    val_vals = [year_split[y]["val"] for y in years]
    test_vals = [year_split[y]["test"] for y in years]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(years, train_vals, label="训练集", color=COLORS["train"])
    ax.bar(years, val_vals, bottom=train_vals, label="验证集", color=COLORS["val"])
    bottom2 = [t + v for t, v in zip(train_vals, val_vals)]
    ax.bar(years, test_vals, bottom=bottom2, label="测试集", color=COLORS["test"])

    for i, y in enumerate(years):
        total = train_vals[i] + val_vals[i] + test_vals[i]
        ax.text(y, total + 20, str(total), ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("年份")
    ax.set_ylabel("样本数量")
    ax.set_xticks(years)
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_3_year_split.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig4_3_year_split.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_label_by_year(splits: dict[str, list[dict[str, str]]]) -> None:
    train_val = splits["train"] + splits["val"]
    test = splits["test"]

    def yearly_ratio(rows: list[dict[str, str]]) -> tuple[list[int], list[float]]:
        by_year: dict[int, list[str]] = {}
        for r in rows:
            by_year.setdefault(int(r["year"]), []).append(r["credit_risk_label"])
        years = sorted(by_year.keys())
        ratios = []
        for y in years:
            labels = by_year[y]
            g = labels.count("0")
            p = labels.count("1")
            ratios.append(p / g if g else 0)
        return years, ratios

    years_tr, ratio_tr = yearly_ratio(train_val)
    years_te, ratio_te = yearly_ratio(test)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(years_tr, ratio_tr, "o-", color=COLORS["train"], linewidth=2,
            markersize=7, label="训练+验证 (2018–2022)")
    ax.scatter(years_te, ratio_te, s=100, color=COLORS["test"], zorder=5,
               label="测试集 (2023)", marker="D")
    for y, r in zip(years_tr, ratio_tr):
        ax.annotate(f"{r:.2f}", (y, r), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9, color=COLORS["train"])
    for y, r in zip(years_te, ratio_te):
        ax.annotate(f"{r:.2f}", (y, r), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9, color=COLORS["test"])

    ax.set_xlabel("年份")
    ax.set_ylabel("非投资级 / 投资级 比值")
    ax.set_xticks(sorted(set(years_tr + years_te)))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_4_temporal_shift.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig4_4_temporal_shift.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_chinese_font()
    OUT_DIR.mkdir(exist_ok=True)
    splits = load_splits()
    plot_sample_scale(splits)
    plot_label_distribution(splits)
    plot_year_distribution(splits)
    plot_label_by_year(splits)
    print(f"Figures saved to {OUT_DIR.resolve()}")
    for p in sorted(OUT_DIR.glob("fig4_*")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
