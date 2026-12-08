# R2-1 补充实验包：firm-disjoint + 去掉企业标识

给审稿人 2 第 1 条用。主实验（时序 2010–2015 / 2016）保持不变；本目录只跑**企业不重叠**的补充表。

## 方案（已按数据核对过）

1. **不要写「原实验从未输入企业 ID」。** 成稿配置 `cat_columns=null`，CCR-S 实际输入了 `Name, Symbol, CIK`，CCR-L 输入了 `Corporation, CIK, Ticker`。回复信应写：原稿把标识符当作类别特征；修订中补充实验将它们从输入中删除。
2. **主表仍用原来的时序切分**（业务上用过去年份预测下一年，同一家公司跨年出现是正常的）。
3. **补充实验**（本文件夹）：
   - 类别特征只留评级机构和行业（不含公司名 / ticker / CIK）。
   - GPT 文本里的公司名、ticker、CIK 用规则替换成 `the company`，不重新调用 LLM。
   - 划分仍是 train=2010–2015、test=2016，但**任何公司只出现在一侧**。两边都出现过的公司按哈希把约 20% 分到 test、80% 分到 train。
   - 只报 GST-CCR 全模型 + 12 个 baseline，两个数据集，不做消融。S1 仍会先训一遍，只为估计 MCA 均值，不进补充表。
4. 纯「2016 年新公司」只有 CCR-S 78 条、CCR-L 66 条，不够做表。哈希 80/20 后大约：CCR-S test 154 条，CCR-L test 275 条。统计见 `data/split_stats.json`。

## 种子

记不清 4 个 seed 时，先跑你仓库里出现过、又比较常规的一组：

```
42  3407  1024  0
```

还想试记忆中的另外几个：

```
SEEDS=all bash run_all.sh
```

会再加上 `114514 10 256`。不要把现在精简包里那条 seed=42 的旧结果和这里混平均——划分和输入都变了。

## 在服务器上跑

```bash
cd r2_firm_disjoint_exp
pip install -r requirements.txt
# GATE / TabTransformer / AutoInt 另需 pytorch-tabular 环境
python prepare_data.py          # 已在本地生成过数据则可跳过
export PYTHONPATH=$PWD/code:$PYTHONPATH

# 默认 4 seed × 2 数据集
bash run_all.sh

# 或分步
python run_r2.py --which gst --seeds core
python run_r2.py --which ml  --seeds core
python run_r2.py --which dl  --seeds core

# 只跑一个数据集 / 自定义 seed
python run_r2.py --which gst --datasets cr --seeds "42,3407"
```

GST-CCR 结果：`results/{cr,cr2}/seed*/S1_C21/hist_metrics.csv`  
选点规则与成稿相同：val-AUC 最大 epoch 的 test 指标。

## 回复信可写的要点

- 主实验时序切分对应真实评级场景（用历史财报预测下一年），公司跨年重复是数据生成过程，不是随机泄漏。
- 原稿类别特征含标识符；补充实验删除标识符、遮蔽文本中的公司名，并强制 train/test 公司不交。
- 补充表用于检验模型是否依赖「记住公司」；主结论仍以时序切分为准。
