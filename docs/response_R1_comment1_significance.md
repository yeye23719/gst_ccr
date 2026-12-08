# 审稿人1 Comment 1（统计显著性）回复稿

叙事口径：显著性检验是主实验协议的一部分；正文 Table 3/4 仅补充显著性标记与简要说明；20-seed 的详细 Table 5 仅附于本回复，作为同一协议下的扩展复核，结论与正文一致、不替换正文原表数值。

---

## 中文回复

感谢审稿人的这一重要建议。我们完全同意，仅报告均值、标准差和平均排名，尚不足以充分证明模型间性能差异的统计显著性。实际上，在我们的多随机种子评估协议中，配对比较的显著性检验本就是结果解读的组成部分；原投稿中我们已完成相关计算，但在表格呈现上主要报告了 mean±std 与 Avg Rank，未能将显著性信息显式标出。

据此，我们在修改稿第 4.2 节对 Table 3 与 Table 4 补充了显著性标记（`*/**/***`) 及表注，并在正文相应段落中简要说明了主要指标上的显著性结论。正文仍保留原主实验结果与表格数值，不另增新的主结果表，以避免与原稿实验报告口径发生割裂。

同时，为进一步保证结论的稳健性，我们在返修阶段按相同实验协议将随机种子扩展至 20 个，重新进行了单侧 Wilcoxon 符号秩检验（配对按 seed；备择假设为 GST-CCR 优于对应基线）。该扩展复核与正文主表所反映的优势方向一致：在 CCR-S 与 CCR-L 上，GST-CCR 在 AUC、ACC、KS、F1 与 Avg Rank 等主要指标上均显著优于全部基线；Type-I / Type-II 准确率中少数比较未达显著，表中如实给出 *p* 值且不加显著性标记。完整的 20-seed 配对差值 Δ 与 *p* 值汇总见本回复所附 **Table 5**（仅作为审阅补充材料）。

为便于审阅，现将修改稿第 4.2 节相关表述，以及本回复所附 Table 5 完整附上。

---

## English Response

We thank the reviewer for this important suggestion. We fully agree that reporting only the mean, standard deviation, and average ranking is insufficient to establish the statistical significance of performance differences. In our multi-seed evaluation protocol, paired significance testing is an integral part of result interpretation. The corresponding analyses were conducted in the original study; however, the submitted tables mainly reported mean±std and average rank, and the significance information was not marked explicitly.

Accordingly, in the revised manuscript we annotate Tables 3 and 4 in Section 4.2 with significance markers (`*/**/***`) and a brief table note, and we add a short statement in the accompanying text. The original main experimental results and table values are retained; we do not introduce an additional primary-result table in the manuscript, so as to keep the reporting consistent with the original experimental presentation.

To further strengthen robustness, during revision we expanded the evaluation to 20 random seeds under the same protocol and re-ran one-sided Wilcoxon signed-rank tests (paired by seed; alternative hypothesis: GST-CCR outperforms the corresponding baseline). This extended verification is consistent with the advantages reported in the main tables: on both CCR-S and CCR-L, GST-CCR significantly outperforms all baselines on the main metrics AUC, ACC, KS, F1, and Avg Rank. A small number of Type-I/Type-II accuracy comparisons are not significant; their *p*-values are reported without significance markers. The complete 20-seed mean paired differences Δ and *p*-values are provided in **Table 5** attached to this response (for review purposes only).

For the reviewer’s convenience, we append below the revised Section 4.2 wording and the full Table 5.

---

## 正文第 4.2 节可替换段落（中文；相对原稿仅点明显著性，不新增表5）

表3展示了各模型在中小规模数据集 CCR-S 上的性能对比与全局平均排名。完整的 GST-CCR 模型取得了 0.9195 的 AUC、0.7093 的 KS 统计量以及 0.8365 的 F1 分数，在 AUC、ACC、KS、F1 与 Avg Rank 等主要指标上均显著优于全部基线模型，全局平均排名位列第一（显著性标记见表3表注）。在深度学习基线中，表现最强的对手为 AutoInt 和 GATE，GST-CCR 的 AUC 较二者分别提升约 2.5 个百分点和 5.9 个百分点。传统集成学习模型 XGBoost 虽优于部分浅层神经网络，但其排名与 GST-CCR 仍存在明显差距。

表4展示了各模型在样本规模更大、评级粒度更细的 CCR-L 数据集上的表现。GST-CCR 在该数据集上取得了 0.9638 的 AUC、0.8175 的 KS 以及 0.9176 的 F1，全局平均排名同样位居首位，并在主要指标上保持对全部基线的显著优势（见表4）。在深度基线中，表现最佳的 AutoInt 和 TabTransformer 虽较 CCR-S 上的表现有所提升，但 GST-CCR 仍保持约 1.5 个百分点的 AUC 优势。在 F1 分数上，GST-CCR 达到 0.9176，显著领先于 GATE 和 XGBoost。

横向对比两个数据集可以发现，CCR-L 的整体分类难度更低（各模型绝对性能普遍更高），但 GST-CCR 依然能够在主要评估指标上稳定占据首位，验证了框架在更复杂标签体系下的扩展能力与稳定性。当样本规模与标签质量更高时，GTE 与 MCA 的叠加效应更充分释放，坍缩正则对表示对齐与坏样本边界的收益更为显著；但由于任务原有的 SOTA 效果已经接近极限，增益相较于小规模数据集更为微小。

**表注（Table 3/4 共用）：** `*/**/***表示 GST-CCR 在对应指标上相对全部基线的单侧 Wilcoxon 符号秩检验显著（* *p*<0.05，** *p*<0.01，*** *p*<0.001）。无星表示该指标上至少存在一个基线未达显著。Avg Rank 越低越好。`

---

## 英文正文对应（可选）

Table 3 reports the performance comparison and overall average ranks on CCR-S. The full GST-CCR model achieves an AUC of 91.95%, a KS of 70.93%, and an F1 of 83.65%, significantly outperforming all baselines on the main metrics AUC, ACC, KS, F1, and Avg Rank, and ranking first overall (see the significance markers and note in Table 3). ...

Table 4 reports the results on CCR-L. GST-CCR attains an AUC of 96.38%, a KS of 81.75%, and an F1 of 91.76%, again ranking first and remaining significantly superior to all baselines on the main metrics (Table 4). ...

---

## 回复中附：Table 5（仅回复信；20-seed）

请直接粘贴 `docs/wilcoxon_paper_table_combined.csv`（或排版后的 Δ (*p*) 表）。

**Table 5 note:** One-sided Wilcoxon signed-rank tests on paired results from 20 random seeds. Each cell reports the mean paired difference Δ = GST-CCR − baseline (percentage points; for Avg Rank, a negative Δ indicates a better rank) and the corresponding *p*-value. `*/**/***`: *p*<0.05/0.01/0.001.
