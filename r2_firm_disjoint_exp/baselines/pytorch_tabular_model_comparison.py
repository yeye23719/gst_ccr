import os
import random
import numpy as np
import torch
from dataclasses import dataclass, field

import pandas as pd
from pytorch_tabular import TabularModel
from pytorch_tabular.models import (
    CategoryEmbeddingModelConfig,
    FTTransformerConfig,
    TabNetModelConfig,
    GatedAdditiveTreeEnsembleConfig,
    TabTransformerConfig,
    AutoIntConfig
)
from pytorch_tabular.config import DataConfig, OptimizerConfig, TrainerConfig, ExperimentConfig
from pytorch_tabular.models.common.heads import LinearHeadConfig
from transformers import HfArgumentParser

from crmm.arguments import MultimodalDataArguments
from crmm.dataset.data_info import resolve_feature_cols
from crmm.dataset.multimodal_data import MultimodalData
from crmm.metrics import calc_classification_metrics_benchmark

# =====================================================================
# 1. 接收 Bash 传来的种子，并在 PyTorch 底层彻底锁死随机性
# =====================================================================
global_seed = int(os.environ.get('GLOBAL_SEED', 42))

random.seed(global_seed)
np.random.seed(global_seed)
torch.manual_seed(global_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(global_seed)
    torch.cuda.manual_seed_all(global_seed)
# 强制 cuDNN 使用确定性算法，牺牲微小速度换取绝对复现
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"======================================================")
print(f"DL Benchmark 已启动，当前使用的全局严格随机种子为: {global_seed}")
print(f"======================================================")


# to run this file, one should activate the env for `pytorch_tabular`!

@dataclass
class PytorchTabularBenchmarkArguments(MultimodalDataArguments):
    excel_path: str = field(default=None, metadata={"help": "Path to the Excel file to save the results."})
    epochs: int = field(default=50, metadata={"help": "Number of epoch"})
    batch_size: int = field(default=300, metadata={"help": "Number of batch_size"})

class PytorchTabularBenchmark:
    def __init__(self, data_args: PytorchTabularBenchmarkArguments):
        self.data_args = data_args
        benchmark_data = MultimodalData(data_args, preprocess=False)
        dataset_cols = resolve_feature_cols(
            data_args.dataset_name, getattr(data_args, 'cat_columns', None),
        )
        keep = dataset_cols['num'] + dataset_cols['cat'] + [dataset_cols['label']]
        drop_text = [c for c in ['GPT_description'] if c in benchmark_data.train_data.columns]

        def _slice(df):
            out = df.drop(columns=drop_text, errors='ignore')
            return out.loc[:, [c for c in keep if c in out.columns]]

        self.train_data = _slice(benchmark_data.train_data)
        self.val_data = _slice(benchmark_data.val_data)
        self.test_data = _slice(benchmark_data.test_data)

        self.data_config = DataConfig(
            target=[dataset_cols['label']],
            continuous_cols=dataset_cols['num'],
            categorical_cols=dataset_cols['cat'],
        )
        
        # =====================================================================
        # 2. 将类内部的 seed 统一替换为 global_seed
        # =====================================================================
        self.seed = global_seed
        
        self.trainer_config = TrainerConfig(
            #     auto_lr_find=True, # Runs the LRFinder to automatically derive a learning rate
            batch_size=self.data_args.batch_size,
            max_epochs=self.data_args.epochs,
            early_stopping="valid_loss",  # Monitor valid_loss for early stopping
            early_stopping_mode="min",  # Set the mode as min because for val_loss, lower is better
            early_stopping_patience=self.data_args.epochs,  # No. of epochs of degradation training will wait before terminating
            checkpoints="valid_loss",  # Save best checkpoint monitoring val_loss
            load_best=True,  # After training, load the best checkpoint,
            seed=self.seed,  # 传给 Config (结合外层的 torch.manual_seed 彻底解决 Bug)
            progress_bar="standard"
        )

        self.optimizer_config = OptimizerConfig()

        self.head_config = LinearHeadConfig(
            layers="",  # No additional layer in head, just a mapping layer to output_dim
            dropout=0.1,
            initialization="kaiming"
        ).__dict__  # Convert to dict to pass to the model config (OmegaConf doesn't accept objects)

        # Agreed DL baselines: GATE, TabTransformer, AutoInt.
        # Installed pytorch-tabular crashes in TabNet's create_group_matrix().
        self.model_configs = [
            GatedAdditiveTreeEnsembleConfig(
                task="classification",
                learning_rate=5e-4,
                head="LinearHead",
                head_config=self.head_config,
            ),
            TabTransformerConfig(
                task="classification",
                learning_rate=1e-3,
                head="LinearHead",
                head_config=self.head_config,
            ),
            AutoIntConfig(
                task="classification",
                learning_rate=1e-3,
                head="LinearHead",
                head_config=self.head_config,
            ),
        ]

    def train_and_eval(self):
        # Create a DataFrame to store all the results
        results_list = []
        for model_config in self.model_configs:
            tabular_model = TabularModel(
                data_config=self.data_config,
                model_config=model_config,
                optimizer_config=self.optimizer_config,
                trainer_config=self.trainer_config,
            )
            # =====================================================================
            # 3. 这里的 seed 参数也传入了固定好的 global_seed，实现双保险
            # =====================================================================
            tabular_model.fit(train=self.train_data, validation=self.val_data,
                              seed=self.seed)
            tabular_model.evaluate(self.test_data)
            pred = tabular_model.predict(self.test_data)
            y_true = self.test_data[self.data_config.target]
            
            # 动态匹配列名，兼容新版 PyTorch Tabular 的输出格式
            pred_col = [col for col in pred.columns if 'prediction' in col.lower()][0]
            prob_col = [col for col in pred.columns if 'probability_1' in col.lower() or '1_prob' in col.lower()][0]
            
            y_pred = pred[pred_col]
            y_pred_prob = pred[prob_col]
            result = calc_classification_metrics_benchmark(model_config._model_name,
                                                           y_true.values.squeeze(),
                                                           y_pred.values.squeeze(),
                                                           y_pred_prob.values.squeeze())
            results_list.append(result)
            pd.DataFrame(results_list).to_excel(self.data_args.excel_path, index=False)


if __name__ == '__main__':
    parser = HfArgumentParser([PytorchTabularBenchmarkArguments, ])
    args: PytorchTabularBenchmarkArguments = parser.parse_args_into_dataclasses()[0]

    benchmark = PytorchTabularBenchmark(args)
    benchmark.train_and_eval()