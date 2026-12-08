import os.path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PowerTransformer, QuantileTransformer, OrdinalEncoder, OneHotEncoder
from transformers.utils import logging

from crmm.arguments import MultimodalDataArguments
from .data_info import (
    C3_METADATA_COLS,
    FEATURE_COLS,
    TEMPORAL_HOLDOUT_TEST_YEAR,
    resolve_feature_cols,
)
from .firm_disjoint import (
    FIRM_ID_COL,
    assign_firm_roles,
)
from .multimodal_dataset import MultimodalDataset

logger = logging.get_logger('transformers')


class DataFrameSelector(BaseEstimator, TransformerMixin):
    def __init__(self, attribute_names):
        self.attribute_names = attribute_names

    def fit(self, X, y=None):
        # sklearn>=1.4 requires fitted attributes on estimators used inside Pipeline/ColumnTransformer
        self.n_features_in_ = len(self.attribute_names)
        return self

    def transform(self, X):
        return X[self.attribute_names]


class MultimodalData:
    # `preprocess=False` is adapted and used for pytorch_tabular_model_comparison.PytorchTabularBenchmark
    def __init__(self, data_args: MultimodalDataArguments, preprocess=True):
        self.data_args = data_args
        self.dataset_name = self.data_args.dataset_name
        self.has_val = data_args.use_val
        self.feature_cols = resolve_feature_cols(
            self.dataset_name, self.data_args.cat_columns,
        )
        self.label_values = self.feature_cols['label_values']

        raw_train, raw_test, raw_val = self.split_raw_dataframes(self.feature_cols)
        if preprocess:
            (self.train_data,
             self.test_data,
             self.val_data) = self.preprocess_splits(
                raw_train, raw_test, raw_val, self.feature_cols,
            )
        else:
            self.train_data, self.test_data, self.val_data = raw_train, raw_test, raw_val

        sector_vocab, agency_vocab = self.fit_c3_metadata_vocabs(raw_train)
        train_sid = self.encode_c3_metadata_column(raw_train, 'sector', sector_vocab)
        train_aid = self.encode_c3_metadata_column(raw_train, 'agency', agency_vocab)
        test_sid = self.encode_c3_metadata_column(raw_test, 'sector', sector_vocab)
        test_aid = self.encode_c3_metadata_column(raw_test, 'agency', agency_vocab)
        val_sid = (
            self.encode_c3_metadata_column(raw_val, 'sector', sector_vocab)
            if raw_val is not None else None
        )
        val_aid = (
            self.encode_c3_metadata_column(raw_val, 'agency', agency_vocab)
            if raw_val is not None else None
        )

        fc = self.feature_cols
        self.train_dataset = MultimodalDataset(
            self.train_data.loc[:, fc['text']],
            self.train_data.loc[:, fc['cat']],
            self.train_data.loc[:, fc['num']],
            self.train_data.loc[:, fc['label']],
            sector_ids=train_sid,
            agency_ids=train_aid,
        )
        self.test_dataset = MultimodalDataset(
            self.test_data.loc[:, fc['text']],
            self.test_data.loc[:, fc['cat']],
            self.test_data.loc[:, fc['num']],
            self.test_data.loc[:, fc['label']],
            sector_ids=test_sid,
            agency_ids=test_aid,
        )
        self.val_dataset = MultimodalDataset(
            self.val_data.loc[:, fc['text']],
            self.val_data.loc[:, fc['cat']],
            self.val_data.loc[:, fc['num']],
            self.val_data.loc[:, fc['label']],
            sector_ids=val_sid,
            agency_ids=val_aid,
        ) if self.has_val else None
        self.c3_sector_vocab = sector_vocab
        self.c3_agency_vocab = agency_vocab

    def load_and_preprocess_data(self, feature_cols, preprocess=True):
        raw_train, raw_test, raw_val = self.split_raw_dataframes(feature_cols)
        if not preprocess:
            return raw_train, raw_test, raw_val
        return self.preprocess_splits(raw_train, raw_test, raw_val, feature_cols)

    def _all_description_csv_path(self) -> str:
        suffix = getattr(self.data_args, 'all_description_suffix', '') or ''
        name = f'all(with_description_col){suffix}.csv'
        return os.path.join(self.data_args.data_path, name)

    def split_raw_dataframes(self, feature_cols):
        if self.data_args.dataset_split_strategy == 'preset_splits':
            data_path = self.data_args.data_path
            train_df = pd.read_csv(os.path.join(data_path, 'train.csv'))
            test_df = pd.read_csv(os.path.join(data_path, 'test.csv'))
            val_df = pd.read_csv(os.path.join(data_path, 'val.csv')) if self.has_val else None
            logger.info(
                f"Preset split: n_train={len(train_df)}, "
                f"n_val={0 if val_df is None else len(val_df)}, n_test={len(test_df)}"
            )
            test_df[feature_cols['text']] = ''
            if val_df is not None:
                val_df[feature_cols['text']] = ''
            return train_df, test_df, val_df

        all_df = pd.read_csv(self._all_description_csv_path())
        if self.data_args.dataset_split_strategy == 'random':
            if self.data_args.num_train_samples is not None:
                train_df = all_df[:self.data_args.num_train_samples]
                if self.has_val:
                    remaining_df = all_df[self.data_args.num_train_samples:]
                    val_df = remaining_df[:int(0.1 * len(remaining_df))]
                    test_df = remaining_df[int(0.1 * len(remaining_df)):]
                else:
                    test_df = all_df[self.data_args.num_train_samples:]
                    val_df = None
            else:
                train_df = all_df[:int(0.8 * len(all_df))]
                test_df = all_df[int(0.8 * len(all_df)):]
                if self.has_val:
                    val_df = train_df[:int(0.1 * len(train_df))]
                    train_df = train_df[int(0.1 * len(train_df)):]
                else:
                    val_df = None
        elif self.data_args.dataset_split_strategy in (
            'rolling_window', 'temporal_holdout_last', 'rolling_window_firm_disjoint',
        ):
            all_df = self._add_rating_year(all_df)
            if self.data_args.dataset_split_strategy == 'temporal_holdout_last':
                train_years, test_years = self._resolve_temporal_holdout_last_years(all_df)
            else:
                train_years, test_years = self.data_args.train_years, self.data_args.test_years
            train_df = all_df[all_df['Rating Year'].isin(train_years)]
            test_df = all_df[all_df['Rating Year'].isin(test_years)]
            if self.data_args.dataset_split_strategy == 'rolling_window_firm_disjoint':
                firm_col = FIRM_ID_COL[self.dataset_name]
                train_assigned, test_assigned = assign_firm_roles(
                    train_df[firm_col].astype(str),
                    test_df[firm_col].astype(str),
                )
                n_train_before, n_test_before = len(train_df), len(test_df)
                train_df = train_df[train_df[firm_col].astype(str).isin(train_assigned)]
                test_df = test_df[test_df[firm_col].astype(str).isin(test_assigned)]
                logger.info(
                    f"Firm-disjoint temporal split: firm_col={firm_col}, "
                    f"train_firms={len(train_assigned)}, test_firms={len(test_assigned)}, "
                    f"rows train {n_train_before}->{len(train_df)}, "
                    f"test {n_test_before}->{len(test_df)}"
                )
            logger.info(
                f"Temporal split ({self.data_args.dataset_split_strategy}): "
                f"train_years={train_years}, test_years={test_years}, "
                f"n_train_pool={len(train_df)}, n_test={len(test_df)}, n_all={len(all_df)}"
            )
            if self.data_args.num_train_samples is not None:
                if self.has_val:
                    val_df = train_df[self.data_args.num_train_samples:]
                train_df = train_df[:self.data_args.num_train_samples]
            else:
                if self.has_val:
                    val_df = train_df[:int(0.1 * len(train_df))]
                    train_df = train_df[int(0.1 * len(train_df)):]
                else:
                    val_df = None
        else:
            raise ValueError(f'Unknown dataset_split_strategy: {self.data_args.dataset_split_strategy}')

        test_df[feature_cols['text']] = ''
        if val_df is not None:
            val_df[feature_cols['text']] = ''

        cat_float_cols = ['CIK', 'SIC Code']
        for df in [train_df, test_df, val_df]:
            if df is not None:
                for col in cat_float_cols:
                    if col in df.columns:
                        df[col] = df[col].fillna(-1).astype(int).astype(str)
        return train_df, test_df, val_df

    def preprocess_splits(self, train_df, test_df, val_df, feature_cols):
        num_pipeline = Pipeline([
            ('selector', DataFrameSelector(feature_cols['num'])),
            ('imputer', SimpleImputer(strategy="mean")),
            ('std_scaler', self.get_num_transformer(self.data_args.numerical_transformer_method)),
        ])

        cat_pipeline = Pipeline([
            ('selector', DataFrameSelector(feature_cols['cat'])),
            ('imputer', SimpleImputer(strategy="most_frequent")),
            # for benchmark condition
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
            if self.data_args.cat_encoder == 'ordinal' else OneHotEncoder(handle_unknown='ignore', sparse=False))
        ]) if hasattr(self.data_args, 'cat_encoder') else Pipeline([
            ('selector', DataFrameSelector(feature_cols['cat'])),
            ('imputer', SimpleImputer(strategy="most_frequent")),
        ])

        text_pipeline = Pipeline([
            ('selector', DataFrameSelector(feature_cols['text'])),
        ])

        preprocess_pipeline = ColumnTransformer([
            ('num', num_pipeline, feature_cols['num']),
            ('cat', cat_pipeline, feature_cols['cat']),
            ('text', text_pipeline, feature_cols['text']),
        ])

        preprocess_pipeline.fit(train_df)
        train_preprocessed = preprocess_pipeline.transform(train_df)
        test_preprocessed = preprocess_pipeline.transform(test_df)
        val_preprocessed = preprocess_pipeline.transform(val_df) if self.has_val else None

        cols = feature_cols['num'] + feature_cols['cat'] + feature_cols['text']
        train_preprocessed = pd.DataFrame(train_preprocessed, columns=cols).infer_objects()
        test_preprocessed = pd.DataFrame(test_preprocessed, columns=cols).infer_objects()
        val_preprocessed = pd.DataFrame(val_preprocessed, columns=cols).infer_objects() if self.has_val else None

        train_preprocessed[feature_cols['label']] = train_df[feature_cols['label']].values
        test_preprocessed[feature_cols['label']] = test_df[feature_cols['label']].values
        val_preprocessed[feature_cols['label']] = val_df[feature_cols['label']].values

        return train_preprocessed, test_preprocessed, val_preprocessed

    def fit_c3_metadata_vocabs(self, train_df, min_count: int = 15):
        """Build sector/agency id vocabs from train only; unk id = n_known groups."""
        cols = C3_METADATA_COLS[self.dataset_name]
        vocabs = {}
        for key in ('sector', 'agency'):
            series = train_df[cols[key]].astype(str).fillna('NA')
            counts = series.value_counts()
            kept = sorted(counts[counts >= min_count].index.tolist())
            vocabs[key] = {name: i for i, name in enumerate(kept)}
        return vocabs['sector'], vocabs['agency']

    def encode_c3_metadata_column(self, df, which: str, vocab: dict) -> np.ndarray:
        cols = C3_METADATA_COLS[self.dataset_name]
        unk = len(vocab)
        series = df[cols[which]].astype(str).fillna('NA')
        return np.array([vocab.get(v, unk) for v in series], dtype=np.int64)

    def get_datasets(self):
        return self.train_dataset, self.test_dataset, self.val_dataset

    @staticmethod
    def _add_rating_year(all_df):
        date_col = 'Rating Date' if 'Rating Date' in all_df.columns else 'Date'
        all_df = all_df.copy()
        all_df[date_col] = pd.to_datetime(all_df[date_col])
        all_df['Rating Year'] = all_df[date_col].dt.year.astype(int)
        return all_df

    def _resolve_temporal_holdout_last_years(self, all_df):
        if self.dataset_name not in TEMPORAL_HOLDOUT_TEST_YEAR:
            raise ValueError(
                f"temporal_holdout_last is not configured for dataset '{self.dataset_name}'. "
                f"Supported: {list(TEMPORAL_HOLDOUT_TEST_YEAR.keys())}"
            )
        test_year = TEMPORAL_HOLDOUT_TEST_YEAR[self.dataset_name]
        years_in_data = sorted(all_df['Rating Year'].unique().tolist())
        test_years = [test_year]
        train_years = [y for y in years_in_data if y not in test_years]
        if not train_years:
            raise ValueError(f"No training years left after holding out test year {test_year}")
        if test_year not in years_in_data:
            raise ValueError(
                f"Test year {test_year} not found in {self.dataset_name} "
                f"(available years: {years_in_data})"
            )
        return train_years, test_years

    def get_num_transformer(self, num_transform_method):
        if num_transform_method != 'none':
            if num_transform_method == 'yeo_johnson':
                num_transformer = PowerTransformer(method='yeo-johnson')
            elif num_transform_method == 'box_cox':
                num_transformer = PowerTransformer(method='box-cox')
            elif num_transform_method == 'quantile_normal':
                num_transformer = QuantileTransformer(output_distribution='normal')
            elif num_transform_method == 'standard':
                num_transformer = StandardScaler()
            else:
                raise ValueError(f'preprocessing transformer method '
                                 f'{num_transform_method} not implemented')
        else:
            num_transformer = None
        return num_transformer
