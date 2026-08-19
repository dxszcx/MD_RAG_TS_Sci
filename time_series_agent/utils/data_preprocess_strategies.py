"""
时间序列预测Agent系统 - 数据预处理策略库（多变量版本）
封装具体的预处理策略实现
支持多变量数据处理，可指定列名
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.interpolate import interp1d


class DataPreprocessStrategies:
    """
    数据预处理策略类（多变量版本）
    封装各种预处理策略的实现
    所有方法支持 column_name 参数，默认为None时处理所有数值列
    """

    @staticmethod
    def _get_columns_to_process(data: pd.DataFrame, column_name: str) -> list:
        """获取需要处理的列列表"""
        if column_name:
            if column_name not in data.columns:
                raise ValueError(f"列 '{column_name}' 不存在于DataFrame中")
            return [column_name]
        return [col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])]

    @staticmethod
    def handle_missing_values_interpolate(data: pd.DataFrame, column_name: str) -> pd.DataFrame:
        """
        使用插值法处理缺失值

        Args:
            data: 输入数据
            column_name: 列名，如果为None则处理所有数值列

        Returns:
            pd.DataFrame: 处理后的数据
        """
        df = data.copy()
        cols = DataPreprocessStrategies._get_columns_to_process(df, column_name)
        for col in cols:
            df[col] = df[col].interpolate(method='linear')
        return df

    @staticmethod
    def handle_missing_values_forward_fill(data: pd.DataFrame, column_name: str) -> pd.DataFrame:
        """
        使用前向填充处理缺失值
        """
        df = data.copy()
        cols = DataPreprocessStrategies._get_columns_to_process(df, column_name)
        for col in cols:
            df[col] = df[col].ffill()
        return df

    @staticmethod
    def handle_missing_values_backward_fill(data: pd.DataFrame, column_name: str) -> pd.DataFrame:
        """
        使用后向填充处理缺失值
        """
        df = data.copy()
        cols = DataPreprocessStrategies._get_columns_to_process(df, column_name)
        for col in cols:
            df[col] = df[col].bfill()
        return df

    @staticmethod
    def handle_missing_values_mean(data: pd.DataFrame, column_name: str) -> pd.DataFrame:
        """
        使用均值填充处理缺失值
        """
        df = data.copy()
        cols = DataPreprocessStrategies._get_columns_to_process(df, column_name)
        for col in cols:
            mean_value = df[col].mean()
            df[col] = df[col].fillna(mean_value)
        return df

    @staticmethod
    def handle_missing_values_median(data: pd.DataFrame, column_name: str) -> pd.DataFrame:
        """
        使用中位数填充处理缺失值
        """
        df = data.copy()
        cols = DataPreprocessStrategies._get_columns_to_process(df, column_name)
        for col in cols:
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)
        return df

    @staticmethod
    def handle_missing_values_drop(data: pd.DataFrame, column_name: str) -> pd.DataFrame:
        """
        删除含有缺失值的行
        """
        df = data.copy()
        cols = DataPreprocessStrategies._get_columns_to_process(df, column_name)
        df = df.dropna(subset=cols)
        return df

    @staticmethod
    def handle_missing_values_zero(data: pd.DataFrame, column_name: str) -> pd.DataFrame:
        """
        使用0填充缺失值
        """
        df = data.copy()
        cols = DataPreprocessStrategies._get_columns_to_process(df, column_name)
        for col in cols:
            df[col] = df[col].fillna(0)
        return df

    @staticmethod
    def detect_outliers_iqr(data: pd.DataFrame, threshold: float,
                            column_name: str) -> dict:
        """
        使用IQR方法检测异常值
        """
        cols = DataPreprocessStrategies._get_columns_to_process(data, column_name)
        all_outlier_info = {}
        total_count = 0

        for col in cols:
            values = data[col].dropna().values
            q1 = np.percentile(values, 25)
            q3 = np.percentile(values, 75)
            iqr = q3 - q1
            lower_bound = q1 - threshold * iqr
            upper_bound = q3 + threshold * iqr

            outlier_mask = (data[col] < lower_bound) | (data[col] > upper_bound)
            outlier_indices = data[outlier_mask].index.tolist()
            outlier_values = data[outlier_mask][col].tolist()
            total_count += len(outlier_indices)

            all_outlier_info[col] = {
                'method': 'iqr',
                'lower_bound': float(lower_bound),
                'upper_bound': float(upper_bound),
                'outlier_indices': outlier_indices,
                'outlier_values': outlier_values,
                'count': len(outlier_indices),
            }

        return {
            'method': 'iqr',
            'columns': all_outlier_info,
            'total_count': total_count,
            'count': total_count,
        }

    @staticmethod
    def detect_outliers_zscore(data: pd.DataFrame, threshold: float,
                               column_name: str) -> dict:
        """
        使用Z-score方法检测异常值
        """
        cols = DataPreprocessStrategies._get_columns_to_process(data, column_name)
        all_outlier_info = {}
        total_count = 0

        for col in cols:
            values = data[col].dropna().values
            z_scores = stats.zscore(values)

            outlier_mask = np.abs(z_scores) > threshold
            outlier_indices = data[outlier_mask].index.tolist()
            outlier_values = data[outlier_mask][col].tolist()
            total_count += len(outlier_indices)

            all_outlier_info[col] = {
                'method': 'zscore',
                'threshold': threshold,
                'outlier_indices': outlier_indices,
                'outlier_values': outlier_values,
                'count': len(outlier_indices),
            }

        return {
            'method': 'zscore',
            'columns': all_outlier_info,
            'total_count': total_count,
            'count': total_count,
        }

    @staticmethod
    def detect_outliers_percentile(data: pd.DataFrame, lower_percentile: float,
                                    upper_percentile: float,
                                    column_name: str) -> dict:
        """
        使用百分位数方法检测异常值
        """
        cols = DataPreprocessStrategies._get_columns_to_process(data, column_name)
        all_outlier_info = {}
        total_count = 0

        for col in cols:
            values = data[col].dropna().values
            lower_bound = np.percentile(values, lower_percentile)
            upper_bound = np.percentile(values, upper_percentile)

            outlier_mask = (data[col] < lower_bound) | (data[col] > upper_bound)
            outlier_indices = data[outlier_mask].index.tolist()
            outlier_values = data[outlier_mask][col].tolist()
            total_count += len(outlier_indices)

            all_outlier_info[col] = {
                'method': 'percentile',
                'lower_bound': float(lower_bound),
                'upper_bound': float(upper_bound),
                'outlier_indices': outlier_indices,
                'outlier_values': outlier_values,
                'count': len(outlier_indices),
            }

        return {
            'method': 'percentile',
            'columns': all_outlier_info,
            'total_count': total_count,
            'count': total_count,
        }

    @staticmethod
    def handle_outliers_clip(data: pd.DataFrame, outlier_info: dict,
                              column_name: str) -> pd.DataFrame:
        """
        使用截断法处理异常值
        """
        df = data.copy()
        columns_info = outlier_info.get('columns', {})
        if not columns_info and column_name:
            if column_name in outlier_info:
                columns_info = {column_name: outlier_info}

        for col, info in columns_info.items():
            if col not in df.columns:
                continue
            if 'lower_bound' in info and 'upper_bound' in info:
                df[col] = df[col].clip(lower=info['lower_bound'],
                                        upper=info['upper_bound'])
        return df

    @staticmethod
    def handle_outliers_drop(data: pd.DataFrame, outlier_info: dict,
                              column_name: str) -> pd.DataFrame:
        """
        删除异常值
        """
        df = data.copy()
        columns_info = outlier_info.get('columns', {})
        if not columns_info and column_name:
            if column_name in outlier_info:
                columns_info = {column_name: outlier_info}

        all_indices_to_drop = set()
        for col, info in columns_info.items():
            if 'outlier_indices' in info:
                all_indices_to_drop.update(info['outlier_indices'])
        if all_indices_to_drop:
            df = df.drop(all_indices_to_drop)
        return df

    @staticmethod
    def handle_outliers_interpolate(data: pd.DataFrame, outlier_info: dict,
                                     column_name: str) -> pd.DataFrame:
        """
        使用插值法处理异常值
        """
        df = data.copy()
        columns_info = outlier_info.get('columns', {})
        if not columns_info and column_name:
            if column_name in outlier_info:
                columns_info = {column_name: outlier_info}

        for col, info in columns_info.items():
            if col not in df.columns:
                continue
            if 'outlier_indices' in info:
                df.loc[info['outlier_indices'], col] = np.nan
                df[col] = df[col].interpolate(method='linear')
        return df

    @staticmethod
    def handle_outliers_ffill(data: pd.DataFrame, outlier_info: dict,
                               column_name: str) -> pd.DataFrame:
        """
        使用前向填充处理异常值
        """
        df = data.copy()
        columns_info = outlier_info.get('columns', {})
        if not columns_info and column_name:
            if column_name in outlier_info:
                columns_info = {column_name: outlier_info}

        for col, info in columns_info.items():
            if col not in df.columns:
                continue
            if 'outlier_indices' in info:
                df.loc[info['outlier_indices'], col] = np.nan
                df[col] = df[col].ffill()
        return df

    @staticmethod
    def handle_outliers_bfill(data: pd.DataFrame, outlier_info: dict,
                               column_name: str) -> pd.DataFrame:
        """
        使用后向填充处理异常值
        """
        df = data.copy()
        columns_info = outlier_info.get('columns', {})
        if not columns_info and column_name:
            if column_name in outlier_info:
                columns_info = {column_name: outlier_info}

        for col, info in columns_info.items():
            if col not in df.columns:
                continue
            if 'outlier_indices' in info:
                df.loc[info['outlier_indices'], col] = np.nan
                df[col] = df[col].bfill()
        return df

    @staticmethod
    def handle_outliers_mean(data: pd.DataFrame, outlier_info: dict,
                              column_name: str) -> pd.DataFrame:
        """
        使用均值填充处理异常值
        """
        df = data.copy()
        columns_info = outlier_info.get('columns', {})
        if not columns_info and column_name:
            if column_name in outlier_info:
                columns_info = {column_name: outlier_info}

        for col, info in columns_info.items():
            if col not in df.columns:
                continue
            if 'outlier_indices' in info and info['outlier_indices']:
                valid_values = df.loc[~df.index.isin(info['outlier_indices']), col]
                mean_value = valid_values.mean()
                df.loc[info['outlier_indices'], col] = mean_value
        return df

    @staticmethod
    def handle_outliers_median(data: pd.DataFrame, outlier_info: dict,
                                column_name: str) -> pd.DataFrame:
        """
        使用中位数填充处理异常值
        """
        df = data.copy()
        columns_info = outlier_info.get('columns', {})
        if not columns_info and column_name:
            if column_name in outlier_info:
                columns_info = {column_name: outlier_info}

        for col, info in columns_info.items():
            if col not in df.columns:
                continue
            if 'outlier_indices' in info and info['outlier_indices']:
                valid_values = df.loc[~df.index.isin(info['outlier_indices']), col]
                median_value = valid_values.median()
                df.loc[info['outlier_indices'], col] = median_value
        return df

    @staticmethod
    def get_missing_value_strategy_map() -> dict:
        """
        获取缺失值处理策略映射
        """
        return {
            'none': lambda df, **kw: df.copy(),
            'interpolate': DataPreprocessStrategies.handle_missing_values_interpolate,
            'forward_fill': DataPreprocessStrategies.handle_missing_values_forward_fill,
            'backward_fill': DataPreprocessStrategies.handle_missing_values_backward_fill,
            'mean': DataPreprocessStrategies.handle_missing_values_mean,
            'median': DataPreprocessStrategies.handle_missing_values_median,
            'drop': DataPreprocessStrategies.handle_missing_values_drop,
            'zero': DataPreprocessStrategies.handle_missing_values_zero,
        }

    @staticmethod
    def get_outlier_detect_strategy_map() -> dict:
        """
        获取异常值检测策略映射
        """
        return {
            'iqr': DataPreprocessStrategies.detect_outliers_iqr,
            'zscore': DataPreprocessStrategies.detect_outliers_zscore,
            'percentile': DataPreprocessStrategies.detect_outliers_percentile,
            'none': lambda data, **kwargs: {
                'method': 'none', 'count': 0, 'columns': {}, 'total_count': 0
            },
        }

    @staticmethod
    def get_outlier_handle_strategy_map() -> dict:
        """
        获取异常值处理策略映射
        """
        return {
            'none': lambda df, **kwargs: df.copy(),
            'clip': DataPreprocessStrategies.handle_outliers_clip,
            'drop': DataPreprocessStrategies.handle_outliers_drop,
            'interpolate': DataPreprocessStrategies.handle_outliers_interpolate,
            'ffill': DataPreprocessStrategies.handle_outliers_ffill,
            'bfill': DataPreprocessStrategies.handle_outliers_bfill,
            'mean': DataPreprocessStrategies.handle_outliers_mean,
            'median': DataPreprocessStrategies.handle_outliers_median,
        }