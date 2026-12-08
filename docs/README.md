# 核心实验包：GPT 文本 + CMML / S1 / Collapse (C21)

本目录为 **GPT-3.5 文本** 下的核心实验与消融：**CMML baseline → +S1 → +Collapse**。

## 实验设计

| 变体 | 目录名 | 说明 |
|------|--------|------|
| **CMML** | `PaperBERT` | 舒志强 CMML baseline：BERT joint，`c3_mode=off` |
| **+S1** | `S1` | grouped S1（k1 pool_only），`c3_mode=off` |
| **+Collapse** | `S1_C21` | S1 + C21 全局均值 collapse，means 来自 S1 |

共 **6 组**：`cr`（CCR-S）× 3 + `cr2`（CCR-L）× 3。

## 协议

- **文本**：GPT-3.5 → `data/cr/all(with_description_col).csv`、`data/cr2/all(with_description_col).csv`
- **划分**：rolling_window，train 2010–2015，test 2016
- **训练**：100 epoch，`weighted_avg` 集成，不使用 `load_best_model_at_end`
- **选点**：val-AUC 最大 epoch 的 test 指标（见各 `hist_metrics.csv`）
- **Collapse**：训练集全局 mean（Tier-1 C21），`z - mean`；对比支路 + 分类支路均减均值

## 目录结构

```
core_gpt_cmml_s1_collapse/
  code/              main_runner.py + crmm/ 完整模型代码
  scripts/           复现脚本、compute_c3_means、Table2 排名
  data/cr, cr2/      完整数据集（数值/类别/GPT 文本）
  exps/              复现时自动下载 HF 模型（精简包不含缓存）
  results/           hist_metrics + 训练配置 + c3_means + COMPARISON.json（无 checkpoint）
  docs/              本说明、TABLE2_RANKINGS.json
  MANIFEST.txt       文件清单
```

## 复现

```bash
cd core_gpt_cmml_s1_collapse
pip install -r code/requirements.txt   # 若缺失，见主项目 requirements.txt
export PYTHONPATH=$PWD/code
bash scripts/run_all_gpt.sh
python scripts/compute_table2_ranking.py --results_root results --out_json docs/TABLE2_RANKINGS.json
```

## val-AUC 选点结果

### CCR-S (cr)

| 变体 | AUC | epoch |
|------|-----|-------|
| CMML | 0.9108 | 47 |
| S1 | 0.9136 | 80 |
| **Collapse** | **0.9241** | 34 |

### CCR-L (cr2)

| 变体 | AUC | epoch |
|------|-----|-------|
| CMML | 0.9581 | 62 |
| **S1** | **0.9655** | 47 |
| Collapse | 0.9635 | 16 |

完整指标见 `results/COMPARISON.json`。

## Table 2 排名（分数据集，val-AUC 选点）

详见 `docs/TABLE2_RANKINGS.json`。

| 数据集 | CMML | S1 | Collapse | 最优 |
|--------|------|-----|----------|------|
| CCR-S aggregate | 2.60 | 1.80 | **1.60** | Collapse |
| CCR-L aggregate | 2.20 | **1.40** | 2.40 | S1 |

## 关键结论

- **CCR-S**：Collapse 在 AUC/KS/Type2 上最优，综合排名第一
- **CCR-L**：S1 综合最优；Collapse AUC 接近 S1（0.9635 vs 0.9655），主表受 ep16 早停选点影响
- Collapse means：`results/c3_means/cr_S1.pt`、`cr2_S1.pt`

## 打包说明

- **精简包约 ~25MB**（已移除 checkpoint、HF 缓存、非 GPT 数据副本）
- 保留：`hist_metrics.csv`、训练配置 JSON、`c3_means/`、`COMPARISON.json`、GPT 文本数据、完整代码
- 复现训练需联网下载 RoBERTa；仅分析指标无需重新训练
- 打包脚本：主项目 `scripts/package_core_gpt_experiment.sh`
