#!/usr/bin/env python3
"""
使用 sample_generator.py 完成数据加载、划分、样本构建和拟合样本集提取的完整流程
使用 load_and_convert 统一处理数据加载
支持 RF 模型的多变量单任务预测
"""

import os
import numpy as np
import pandas as pd
import traceback
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List, Union
from sklearn.preprocessing import StandardScaler
# 导入 sample_generator 中的函数
from time_series_agent.utils.sample_generator import (
    load_and_convert,
    split_dataset,
    build_samples,
    get_dataset_length
)

from time_series_agent.config.default_config import input_columns, target_column
from sklearn.metrics import mean_absolute_error, mean_squared_error

def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    计算 MAPE (Mean Absolute Percentage Error)
    公式: (1/n) * Σ |(y_true - y_pred) / y_true| * 100
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 避免除以零
    mask = y_true != 0
    if not np.any(mask):
        return float('inf')

    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return float(mape)


def run_complete_flow(
    csv_path: str,
    save_dir: str = "data_cache",
    date_column: str = "date",
    history_len: int = 512,
    future_len: int = 96,
    input_features: list = None,
    target: Union[str, List[str]] = None,
    fit_history_len: int = 10,
    fit_future_len: int = 1,
    fit_step: int = 1
) -> dict:
    """
    执行完整的数据流程

    Args:
        csv_path: CSV文件路径
        save_dir: 保存目录
        date_column: 日期列名
        history_len: 历史窗口步长（用于总样本集）
        future_len: 预测步长（用于总样本集）
        input_features: 输入特征变量列表
        target: 目标变量，可以是字符串（单目标）或字符串列表（多目标）
        fit_history_len: 拟合样本集的历史窗口步长
        fit_future_len: 拟合样本集的预测步长
        fit_step: 拟合样本集的滑动步长

    Returns:
        dict: 包含所有中间结果的字典
    """
    if input_features is None:
        input_features = input_columns
    if target is None:
        target = target_column

    result = {}

    # ============================================================
    # 步骤1: 加载并转换数据（包含日期解析和列筛选）
    # ============================================================

    print("\n" + "=" * 60)
    print("步骤1: 加载并转换数据 (load_and_convert)")
    print("=" * 60)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"数据文件不存在: {csv_path}")

    df = load_and_convert(
        file_path=csv_path,
        date_column=date_column,
        value_columns=input_features
    )

    print(f"数据加载完成，形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    print(f"时间范围: {df.index[0]} 到 {df.index[-1]}")

    result['data'] = df

    # ============================================================
    # 步骤2: 数据集长度计算（验证数据量）
    # ============================================================

    print("\n" + "=" * 60)
    print("步骤2: 数据集长度计算")
    print("=" * 60)

    data_length = get_dataset_length(df)
    print(f"数据集总长度: {data_length}")
    result['data_length'] = data_length

    # ============================================================
    # 步骤3: 划分数据集（前一半RAG，后一半测试）
    # ============================================================

    print("\n" + "=" * 60)
    print("步骤3: 划分数据集（前一半RAG，后一半测试）")
    print("=" * 60)

    test_file, rag_file = split_dataset(
        df,
        save_dir=save_dir,
        history_len=history_len,
        future_len=future_len
    )

    print(f"测试数据文件: {test_file}")
    print(f"RAG数据文件: {rag_file}")

    result['test_file'] = test_file
    result['rag_file'] = rag_file

    # ============ 修改：使用 index_col=0 直接恢复时间索引 ============
    test_df = pd.read_csv(test_file, index_col=0)
    test_df.index = pd.to_datetime(test_df.index)

    print(f"测试数据形状: {test_df.shape}")
    print(f"测试数据列名: {list(test_df.columns)}")
    print(f"测试数据时间范围: {test_df.index[0]} 到 {test_df.index[-1]}")

    result['test_data'] = test_df

    # ============================================================
    # 步骤4: 对测试数据构建总样本集 (history_len, future_len)
    # ============================================================

    print("\n" + "=" * 60)
    print(f"步骤4: 构建总样本集 (history_len={history_len}, future_len={future_len})")
    print("=" * 60)

    X_total, Y_total = build_samples(
        df=test_df,
        history_len=history_len,
        future_len=future_len,
        input_features=input_features,
        target=target,
        save_dir=save_dir,
        step=1
    )

    print(f"总样本集X形状: {X_total.shape}")
    print(f"总样本集Y形状: {Y_total.shape}")
    print(f"总样本数: {X_total.shape[0]}")

    result['X_total'] = X_total
    result['Y_total'] = Y_total

    # ============================================================
    # 步骤5: 取最后一个样本的历史序列 X
    # ============================================================

    print("\n" + "=" * 60)
    print("步骤5: 取最后一个样本的历史序列 X")
    print("=" * 60)

    last_sample_X = X_total[-1]  # (history_len, n_features)
    last_sample_Y = Y_total[-1]  # (future_len, n_targets) 或 (future_len,)

    print(f"最后样本的历史序列X形状: {last_sample_X.shape}")
    print(f"最后样本的目标Y形状: {last_sample_Y.shape}")

    result['last_sample_X'] = last_sample_X
    result['last_sample_Y'] = last_sample_Y

    # ============================================================
    # 步骤6: 对 X 构建拟合样本集 (fit_history_len, fit_future_len)
    # ============================================================

    print("\n" + "=" * 60)
    print(f"步骤6: 对X构建拟合样本集 (history_len={fit_history_len}, future_len={fit_future_len})")
    print("=" * 60)

    # 将 last_sample_X 转换为 DataFrame
    X_df = pd.DataFrame(
        last_sample_X,
        columns=input_features
    )

    print(f"转换后的X_df形状: {X_df.shape}")
    print(f"X_df列名: {list(X_df.columns)}")

    # ============ 使用修改后的 build_samples 构建多变量拟合样本集 ============
    # target 传入 input_features，预测所有变量
    X_fit, Y_fit = build_samples(
        df=X_df,
        history_len=fit_history_len,
        future_len=fit_future_len,
        input_features=input_features,
        target=input_features,  # 预测所有变量
        save_dir=save_dir,
        step=fit_step
    )

    print(f"拟合样本集X_fit形状: {X_fit.shape}")
    print(f"拟合样本集Y_fit形状: {Y_fit.shape}")
    print(f"拟合样本数: {X_fit.shape[0]}")

    result['X_fit'] = X_fit
    result['Y_fit'] = Y_fit

    # ============================================================
    # 步骤7: 打印最终结果摘要
    # ============================================================

    print("\n" + "=" * 60)
    print("流程完成！结果摘要")
    print("=" * 60)

    target_str = target if isinstance(target, str) else f"{len(target)}个目标变量"
    print(f"目标变量: {target_str}")
    print(f"原始数据: {df.shape}")
    print(f"测试数据: {test_df.shape}")
    print(f"总样本集 X_total: {X_total.shape}")
    print(f"总样本集 Y_total: {Y_total.shape}")
    print(f"最后一个样本 X: {last_sample_X.shape}")
    print(f"最后一个样本 Y: {last_sample_Y.shape}")
    print(f"拟合样本集 X_fit: {X_fit.shape}")
    print(f"拟合样本集 Y_fit: {Y_fit.shape}")

    result['summary'] = {
        'data_shape': df.shape,
        'test_data_shape': test_df.shape,
        'X_total_shape': X_total.shape,
        'Y_total_shape': Y_total.shape,
        'last_sample_X_shape': last_sample_X.shape,
        'last_sample_Y_shape': last_sample_Y.shape,
        'X_fit_shape': X_fit.shape,
        'Y_fit_shape': Y_fit.shape,
    }

    return result

def train_and_predict_var(
    last_sample_X: np.ndarray,
    steps: int,
    input_features: List[str],
    target: Union[str, List[str]],
) -> np.ndarray:
    """
    使用 VAR (向量自回归) 模型进行多变量预测
    直接使用最后一个样本的历史序列进行拟合和预测

    Args:
        last_sample_X: 最后一个样本的历史序列，形状 (history_len, n_features)
        steps: 预测步数
        input_features: 输入特征变量列表
        target: 目标变量名称或列表

    Returns:
        np.ndarray: 目标变量的预测值，形状 (steps,)
    """
    from statsmodels.tsa.api import VAR

    if isinstance(target, str):
        target_list = [target]
    else:
        target_list = target
    #maxlags: 最大滞后阶数,criterion: 信息准则 ('aic', 'bic', 'hqic', 'fpe')
    maxlags = 10
    criterion = 'aic'

    print("\n" + "=" * 60)
    print("VAR 模型训练与预测")
    print("=" * 60)
    print(f"历史序列长度: {last_sample_X.shape[0]}")
    print(f"特征数: {last_sample_X.shape[1]}")
    print(f"预测步数: {steps}")
    print(f"最大滞后阶数: {maxlags}")
    print(f"信息准则: {criterion}")

    target_indices = [input_features.index(t) for t in target_list]

    # ============================================================
    # 1. 直接使用最后一个样本的历史序列作为数据
    # ============================================================
    # last_sample_X 形状: (history_len, n_features)
    # VAR 需要 (时间步, 变量数) 格式
    if isinstance(last_sample_X, np.ndarray):
        data = pd.DataFrame(last_sample_X, columns=input_features)
    else:
        data = last_sample_X

    # ============================================================
    # 2. 自动选择最佳滞后阶数
    # ============================================================
    model = VAR(data)
    model_selector = model.select_order(maxlags=maxlags)

    # 选择最优滞后阶数
    selected_lags = getattr(model_selector, criterion)
    print(f"\n根据 {criterion.upper()} 选择的最优滞后阶数: {selected_lags}")

    # ============================================================
    # 3. 训练 VAR 模型
    # ============================================================
    var_model = VAR(data)
    fitted_model = var_model.fit(maxlags=selected_lags)

    print(f"\n模型拟合完成，最终模型的拟合质量")
    print(f"  滞后阶数: {fitted_model.k_ar}")
    print(f"  AIC: {fitted_model.aic:.2f}")
    print(f"  BIC: {fitted_model.bic:.2f}")
    print(f"  HQIC: {fitted_model.hqic:.2f}")

    # ============================================================
    # 4. 多步预测
    # ============================================================
    print(f"\n开始多步预测...")

    # 获取最后一个完整窗口作为初始值
    k_ar = fitted_model.k_ar
    last_window = data.values[-k_ar:]


    print(f"初始窗口形状: {last_window.shape}")

    # 执行多步预测
    try:
        forecast = fitted_model.forecast(
            last_window,
            steps=steps
        )
    except Exception as e:
        import traceback

        print(type(e))
        print(repr(e))
        traceback.print_exc()

        raise

    # forecast 形状: (steps, n_features)
    var_predictions = forecast


    print(f"预测完成，预测值形状: {var_predictions.shape}")

    # ============================================================
    # 5. 提取目标变量的预测值
    # ============================================================
    if len(target_indices) == 1:
        target_predictions = var_predictions[:, target_indices[0]]
    else:
        target_predictions = var_predictions[:, target_indices]

    return target_predictions


def train_and_predict_vecm(
        last_sample_X: np.ndarray,
        steps: int,
        input_features: List[str],
        target: Union[str, List[str]]
) -> np.ndarray:
    """
    使用 VECM 进行多变量预测，自动搜索 deterministic 和信息准则组合，选择最优模型。
    流程：
        1. 对每个 deterministic，调用 select_order 得到各准则下的最优 VAR 阶数 p
        2. 对每个 (deterministic, criterion) 组合：
            - 取 VAR 阶数 p，转换为 VECM 差分滞后阶数 k_ar_diff = p - 1
            - 使用 select_coint_rank (官方推荐) 确定协整秩
            - 拟合 VECM
            - 记录指定的评估指标 (final_metric)
        3. 选择 final_metric 最大的模型作为最终模型（llf 越大越好）
        4. 多步预测

    Args:
        last_sample_X: 历史序列，形状 (history_len, n_features)
        steps: 预测步数
        input_features: 特征名称列表
        target: 目标变量名称或列表


    Returns:
        np.ndarray: 目标变量的预测值
    """
    from statsmodels.tsa.vector_ar.vecm import VECM, select_order, select_coint_rank

    if isinstance(target, str):
        target_list = [target]
    else:
        target_list = target
#maxlags: 搜索 VAR 阶数的最大范围,deterministic_list: 要搜索的确定性项类型列表,criterion_list: 用于选择 VAR 阶数的信息准则列表,final_metric: 最终模型选择指标 ('llf', 'aic', 'bic', 'hqic'),signif: Johansen 检验的显著性水平
    maxlags = 20
    deterministic_list = ['ci', 'co', 'n']
    criterion_list = ['aic', 'bic', 'hqic']
    final_metric = 'llf'  # 最终模型选择指标：'llf' (对数似然值)
    signif = 0.05  # 协整检验显著性水平

    print("\n" + "=" * 70)
    print("VECM 自动模型搜索 (deterministic × criterion)")
    print("=" * 70)
    print(f"历史序列长度: {last_sample_X.shape[0]}, 特征数: {last_sample_X.shape[1]}")
    print(f"预测步数: {steps}, 最大滞后阶数: {maxlags}")
    print(f"搜索 deterministic: {deterministic_list}")
    print(f"搜索准则: {criterion_list}")
    print(f"最终选择指标: {final_metric.upper()}")
    print(f"显著性水平: {signif}")

    target_indices = [input_features.index(t) for t in target_list]
    data = last_sample_X
    n_vars = data.shape[1]

    # 使用 llf（对数似然值）作为模型选择指标，越大越好
    best_metric = -np.inf if final_metric.lower() == 'llf' else np.inf
    best_model = None
    best_params = None
    model_counter = 0

    # 缓存 Johansen 检验结果，避免重复计算
    rank_cache = {}

    # det_order 映射：deterministic -> det_order
    # -1 : 无确定性项
    # 0  : 常数
    # 1  : 趋势
    det_order_map = {
        "n": -1,
        "ci": 0,
        "co": 0,
        "li": 1,
        "lo": 1
    }

    # 提前定义 criterion 到属性名的映射
    # VECMResults 实际可用的属性：llf, sigma_u 等
    # 注意：VECMResults 没有 aic/bic/hqic 属性
    # 但我们仍然保留这些名称用于日志输出
    for det in deterministic_list:
        print(f"\n--- 尝试 deterministic = '{det}' ---")

        # 获取 select_order 结果（对当前 deterministic）
        try:
            order_result = select_order(data, maxlags=maxlags, deterministic=det)
        except Exception as e:
            print(f"  select_order 失败: {e}")
            continue

        selected_orders = order_result.selected_orders
        print(f"  select_order 结果: {selected_orders}")

        for crit in criterion_list:
            lag_var = selected_orders.get(crit)
            if lag_var is None:
                print(f"    准则 {crit.upper()} 无效，跳过")
                continue

            # VAR 阶数为 p，VECM 的差分滞后阶数 k_ar_diff = p - 1
            # 限制 k_ar_diff >= 1（更符合统计习惯）
            k_ar_diff = max(lag_var - 1, 1)

            print(f"    准则 {crit.upper()}: VAR阶数 p={lag_var} → VECM k_ar_diff={k_ar_diff}")

            # ---------- 使用 select_coint_rank (官方推荐) ----------
            cache_key = (det, k_ar_diff)
            if cache_key in rank_cache:
                rank = rank_cache[cache_key]
                print(f"      协整秩 (缓存): {rank}")
            else:
                try:
                    det_order = det_order_map.get(det, 0)
                    rank_result = select_coint_rank(
                        data,
                        det_order=det_order,
                        k_ar_diff=k_ar_diff,
                        signif=signif
                    )
                    print("rank_result.summary()")
                    print(rank_result.summary())

                    # 限制协整秩不超过 n_vars - 1
                    rank = min(rank_result.rank, n_vars - 1)
                    rank_cache[cache_key] = rank
                    print(f"      select_coint_rank (det_order={det_order}): 协整秩 = {rank}")
                except Exception as e:
                    print(f"      select_coint_rank 失败: {e}，跳过该组合")
                    continue

            # ---------- 拟合 VECM ----------
            try:
                model = VECM(data, k_ar_diff=k_ar_diff, coint_rank=rank, deterministic=det)
                fitted = model.fit()

                print("fitted.alpha")
                print(fitted.alpha)
                print("fitted.beta")
                print(fitted.beta)

                model_counter += 1

                # VECMResults 可用属性：llf（对数似然值）
                # 注意：没有 aic/bic/hqic 属性
                llf = fitted.llf

                # 根据 final_metric 获取对应的指标值
                # 只支持 'llf'，因为 VECMResults 没有 aic/bic/hqic
                if final_metric.lower() == 'llf':
                    metric = llf
                else:
                    # 如果用户指定了 aic/bic/hqic，给出警告并使用 llf
                    if final_metric.lower() in ['aic', 'bic', 'hqic']:
                        print(f"      警告: VECMResults 没有 {final_metric.upper()} 属性，改用 LLF")
                    metric = llf

                print({
                    "det": det,
                    "criterion": crit,
                    "p": lag_var,
                    "k": k_ar_diff,
                    "rank": rank,
                    "llf": llf
                })

                # 以 final_metric 为最终选择准则
                # LLF 越大越好
                if metric > best_metric:
                    best_metric = metric
                    best_model = fitted
                    best_params = {
                        'deterministic': det,
                        'criterion': crit,
                        'var_order': lag_var,
                        'k_ar_diff': k_ar_diff,
                        'coint_rank': rank,
                        'llf': llf,
                        'final_metric_value': metric
                    }
            except Exception as e:
                print(f"      拟合 VECM 失败: {e}，跳过")
                continue

    # ============================================================
    # 检查是否找到有效模型
    # ============================================================
    if best_model is None:
        print("\n所有组合均失败，使用后备 VAR 模型")
        from statsmodels.tsa.api import VAR
        var_model = VAR(data)
        order_sel = var_model.select_order(maxlags=maxlags)

        # 使用 BIC 选择阶数
        best_lag = order_sel.selected_orders.get('bic', 1)
        if best_lag is None or best_lag <= 0:
            best_lag = 1

        print(f"  后备 VAR 使用阶数: {best_lag}")

        fitted_var = var_model.fit(best_lag)

        # VAR 预测需要前 best_lag 期数据
        last_obs = data[-best_lag:]
        forecast = fitted_var.forecast(last_obs, steps=steps)
        if len(target_indices) == 1:
            return forecast[:, target_indices[0]]
        else:
            return forecast[:, target_indices]

    # ============================================================
    # 打印最终模型摘要
    # ============================================================
    print("\n" + "-" * 50)
    print("最终选定模型:")
    print("-" * 50)
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    print(f"\n预测步数: {steps}")

    # ============================================================
    # 最终模型预测
    # ============================================================
    try:
        forecast = best_model.predict(steps=steps)
        print(f"预测完成，形状: {forecast.shape}")

        if len(target_indices) == 1:
            result = forecast[:, target_indices[0]]
        else:
            result = forecast[:, target_indices]

        return result

    except Exception as e:
        print(f"预测失败: {e}")
        import traceback
        traceback.print_exc()
        if len(target_indices) == 1:
            return np.zeros(steps)
        else:
            return np.zeros((steps, len(target_indices)))


def train_and_predict_dfm(
        last_sample_X: np.ndarray,
        steps: int,
        input_features: List[str],
        target: Union[str, List[str]]
) -> np.ndarray:
    """
    使用 DFM (动态因子模型) 进行多变量预测，带 Optuna 贝叶斯超参数优化

    搜索空间：
        - k_factors: 1~3
        - factor_order: 1~3
        - error_order: 0~2
        - error_cov_type: ["diagonal"]

    优化策略：
        - Optuna TPE 采样器
        - 使用 AIC 作为模型选择标准
        - 只使用 "powell" 优化器
        - 模型拟合失败直接报错

    Args:
        last_sample_X: 历史序列，形状 (history_len, n_features)
        steps: 预测步数
        input_features: 特征名称列表
        target: 目标变量名称或列表


    Returns:
        np.ndarray: 目标变量的预测值

    Raises:
        RuntimeError: 当模型拟合失败时
    """
    import optuna
    from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
    from sklearn.preprocessing import StandardScaler
    from optuna.samplers import TPESampler
    import warnings
    warnings.filterwarnings("ignore")

    if isinstance(target, str):
        target_list = [target]
    else:
        target_list = target
    # n_trials: Optuna 试验次数
    # random_state: 随机种子
    n_trials = 15
    random_state = 42

    print("\n" + "=" * 70)
    print("DFM (动态因子模型) 训练与预测（带 Optuna 贝叶斯优化 + AIC）")
    print("=" * 70)
    print(f"历史序列长度: {last_sample_X.shape[0]}")
    print(f"特征数: {last_sample_X.shape[1]}")
    print(f"预测步数: {steps}")
    print(f"Optuna 试验次数: {n_trials}")
    print(f"模型选择标准: AIC (越小越好)")
    print(f"优化器: powell")

    target_indices = [input_features.index(t) for t in target_list]

    # ============================================================
    # 1. 数据标准化
    # ============================================================
    scaler = StandardScaler()
    data = scaler.fit_transform(last_sample_X)
    print(f"数据形状: {data.shape}")

    # ============================================================
    # 2. 辅助函数：使用 AIC 评估模型（单次拟合，无 CV）
    # ============================================================
    def evaluate_model_aic(k_factors, factor_order, error_order, error_cov_type):
        """
        使用 AIC 评估模型
        只使用 powell 优化器，失败直接报错

        Returns:
            float: AIC 值

        Raises:
            RuntimeError: 当模型拟合失败或不收敛时
        """
        try:
            model = DynamicFactor(
                endog=data,
                k_factors=k_factors,
                factor_order=factor_order,
                error_order=error_order,
                error_cov_type=error_cov_type
            )

            fitted = model.fit(
                method='powell',
                maxiter=100,
                disp=False
            )
            ret = fitted.mle_retvals

            print(
                f"iterations={ret.get('iterations')}, "
                f"fcalls={ret.get('fcalls')}, "
                f"warnflag={ret.get('warnflag')}, "
                f"converged={ret.get('converged')}"
            )
            # 检查是否收敛
            converged = False
            if hasattr(fitted, 'mle_retvals'):
                converged = fitted.mle_retvals.get('converged', False)
            elif hasattr(fitted, 'converged'):
                converged = fitted.converged
            else:
                converged = True

            if not converged:
                raise RuntimeError(
                    f"DFM 模型未收敛: k_factors={k_factors}, "
                    f"factor_order={factor_order}, error_order={error_order}, "
                    f"error_cov_type={error_cov_type}"
                )

            # 返回 AIC
            return fitted.aic, fitted

        except Exception as e:
            raise RuntimeError(
                f"DFM 模型拟合失败: k_factors={k_factors}, "
                f"factor_order={factor_order}, error_order={error_order}, "
                f"error_cov_type={error_cov_type}\n"
                f"错误信息: {e}"
            )

    # ============================================================
    # 3. 定义 Optuna 目标函数（使用 AIC）
    # ============================================================
    def objective(trial):
        """Optuna 目标函数：使用 AIC 评估 DFM 模型"""

        # 定义超参数搜索空间
        k_factors = trial.suggest_int('k_factors', 1, 3)
        factor_order = trial.suggest_int('factor_order', 1, 3)
        error_order = trial.suggest_int('error_order', 0, 2)
        error_cov_type = trial.suggest_categorical('error_cov_type', ['diagonal'])

        # 评估模型（失败会直接报错，被 Optuna 捕获）
        aic, _ = evaluate_model_aic(k_factors, factor_order, error_order, error_cov_type)

        print(f"    Trial {trial.number}: k={k_factors}, fo={factor_order}, "
              f"eo={error_order}, cov={error_cov_type}, AIC={aic:.2f}")

        return aic

    # ============================================================
    # 4. Optuna 超参数优化
    # ============================================================
    print("\n" + "-" * 50)
    print("开始 Optuna 贝叶斯优化（使用 AIC）...")
    print("-" * 50)

    sampler = TPESampler(seed=random_state)
    study = optuna.create_study(direction='minimize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    best_aic = study.best_value

    print("\n" + "-" * 50)
    print("Optuna 优化完成！")
    print("-" * 50)
    print(f"  最优参数: {best_params}")
    print(f"  最优 AIC: {best_aic:.2f}")
    print(f"  总试验次数: {len(study.trials)}")
    print(f"  完成试验: {len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])}")

    # ============================================================
    # 5. 使用最优参数训练最终模型
    # ============================================================
    print("\n" + "-" * 50)
    print("使用最优参数训练最终模型...")
    print("-" * 50)

    k_factors = best_params['k_factors']
    factor_order = best_params['factor_order']
    error_order = best_params['error_order']
    error_cov_type = best_params['error_cov_type']

    print(f"  k_factors: {k_factors}")
    print(f"  factor_order: {factor_order}")
    print(f"  error_order: {error_order}")
    print(f"  error_cov_type: {error_cov_type}")

    # 使用完整数据训练最终模型
    final_aic, final_model = evaluate_model_aic(
        k_factors, factor_order, error_order, error_cov_type
    )
    print(final_model.mle_retvals)
    print(f"  最终模型 AIC: {final_aic:.2f}")

    # ============================================================
    # 6. 预测
    # ============================================================
    print("\n" + "-" * 50)
    print("开始预测...")
    print("-" * 50)

    try:
        forecast_result = final_model.get_forecast(steps=steps)
        forecast = forecast_result.predicted_mean

        if hasattr(forecast, 'values'):
            dfm_predictions = forecast.values
        else:
            dfm_predictions = forecast

        # 反标准化
        prediction = scaler.inverse_transform(dfm_predictions)

        print(f"预测完成，预测值形状: {prediction.shape}")

        # 提取目标变量的预测值
        if len(target_indices) == 1:
            result = prediction[:, target_indices[0]]
            print(f"目标变量 ({target_list[0]}) 前10步预测值: {result[:10]}")
        else:
            result = prediction[:, target_indices]
            print(f"目标变量 ({target_list}) 预测值形状: {result.shape}")

        return result

    except Exception as e:
        print(f"预测失败: {e}")
        import traceback
        traceback.print_exc()

        if len(target_indices) == 1:
            return np.zeros(steps)
        else:
            return np.zeros((steps, len(target_indices)))




def train_and_predict_rf(
        X_fit: np.ndarray,
        Y_fit: np.ndarray,
        initial_sequence: np.ndarray,
        steps: int,
        input_features: List[str],
        target: Union[str, List[str]],
        n_trials: int = 50,
        cv_splits: int = 3,
        random_state: int = 42,
        verbose: bool = True
) -> np.ndarray:
    """
    使用 Random Forest 模型进行多变量单任务预测（带 Optuna 超参数优化）

    改进方案：
    - Optuna 中使用 TimeSeriesSplit 在全体数据上做交叉验证
    - 最终模型使用全体数据训练
    - 不需要独立的验证集
    """
    import optuna
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_squared_error
    from optuna.samplers import TPESampler

    # 统一 target 为列表
    if isinstance(target, str):
        target_list = [target]
    else:
        target_list = target

    if verbose:
        print("\n" + "=" * 60)
        print("Random Forest 模型训练与预测（带 Optuna + TimeSeriesSplit）")
        print("=" * 60)
        print(f"拟合样本数: {X_fit.shape[0]}")
        print(f"历史窗口: {X_fit.shape[1]}")
        print(f"特征数: {X_fit.shape[2]}")
        print(f"目标数: {Y_fit.shape[2]}")
        print(f"预测步数: {steps}")
        print(f"Optuna 试验次数: {n_trials}")
        print(f"交叉验证折数: {cv_splits}")

    # 获取目标变量的索引
    target_indices = [input_features.index(t) for t in target_list]

    # ============================================================
    # 1. 构造训练数据
    # ============================================================
    n_samples = X_fit.shape[0]
    history_len = X_fit.shape[1]
    n_features = X_fit.shape[2]
    n_targets = Y_fit.shape[2]

    X = X_fit.reshape(n_samples, -1)  # (n_samples, history_len * n_features)
    Y = Y_fit[:, 0, :]  # (n_samples, n_targets)

    if verbose:
        print(f"训练数据 X 形状: {X.shape}")
        print(f"训练数据 Y 形状: {Y.shape}")

    # ============================================================
    # 2. 定义 Optuna 目标函数（在全体数据上使用 TimeSeriesSplit）
    # ============================================================
    def objective(trial):
        """Optuna 目标函数：在全体数据上使用 TimeSeriesSplit 交叉验证"""
        # 定义超参数搜索空间
        n_estimators = trial.suggest_int('n_estimators', 50, 500, step=50)
        max_depth = trial.suggest_int('max_depth', 5, 30)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
        max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', None])

        # 创建模型
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth if max_depth > 0 else None,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            n_jobs=-1
        )

        # ============================================================
        # 在全体数据上使用 TimeSeriesSplit 进行交叉验证
        # ============================================================
        tscv = TimeSeriesSplit(n_splits=cv_splits)
        cv_scores = []

        for train_idx, val_idx in tscv.split(X):
            X_cv_train, X_cv_val = X[train_idx], X[val_idx]
            Y_cv_train, Y_cv_val = Y[train_idx], Y[val_idx]

            model.fit(X_cv_train, Y_cv_train)
            Y_cv_pred = model.predict(X_cv_val)
            mse = mean_squared_error(Y_cv_val, Y_cv_pred)
            cv_scores.append(mse)

        return np.mean(cv_scores)

    # ============================================================
    # 3. Optuna 超参数优化
    # ============================================================
    if verbose:
        print(f"\n开始 Optuna 超参数优化 (在全体数据上交叉验证)...")
        print("=" * 50)

    sampler = TPESampler(seed=random_state)
    study = optuna.create_study(direction='minimize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=verbose)

    best_params = study.best_params

    if verbose:
        print("\n" + "=" * 50)
        print("Optuna 优化完成！")
        print(f"  最优参数: {best_params}")
        print(f"  最优交叉验证 MSE: {study.best_value:.6f}")
        print(f"\n  搜索历史摘要:")
        print(f"    总试验次数: {len(study.trials)}")
        print(f"    完成试验: {len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])}")
        print(f"    最优试验编号: {study.best_trial.number}")

    # ============================================================
    # 4. 使用最优参数在全体数据上训练最终模型
    # ============================================================
    if verbose:
        print(f"\n使用最优参数在全体数据 ({X.shape[0]} 个样本) 上训练最终模型...")

    final_model = RandomForestRegressor(
        n_estimators=best_params['n_estimators'],
        max_depth=best_params['max_depth'] if best_params['max_depth'] > 0 else None,
        min_samples_split=best_params['min_samples_split'],
        min_samples_leaf=best_params['min_samples_leaf'],
        max_features=best_params['max_features'],
        random_state=random_state,
        n_jobs=-1
    )

    final_model.fit(X, Y)

    if verbose:
        print(f"最终模型训练完成")

    # ============================================================
    # 5. 单步自回归预测
    # ============================================================
    if verbose:
        print(f"\n开始单步自回归预测...")

    current_input = initial_sequence.flatten().reshape(1, -1)
    predictions = []

    for step in range(steps):
        pred = final_model.predict(current_input)
        next_step_pred = pred[0]
        predictions.append(next_step_pred)

        if verbose and (step + 1) % 10 == 0:
            print(f"  已预测 {step + 1}/{steps} 步")

        if step < steps - 1:
            current_input = np.hstack([
                current_input[:, n_features:],
                next_step_pred.reshape(1, -1)
            ])

    # ============================================================
    # 6. 提取目标变量的预测值
    # ============================================================
    predictions = np.array(predictions)

    if len(target_indices) == 1:
        target_predictions = predictions[:, target_indices[0]]
    else:
        target_predictions = predictions[:, target_indices]

    if verbose:
        print(f"\n预测完成")
        if len(target_indices) == 1:
            print(f"目标变量 ({target_list[0]}) 预测值 (前10步): {target_predictions[:10]}")
        else:
            print(f"目标变量 ({target_list}) 预测值形状: {target_predictions.shape}")

    return target_predictions


def train_and_predict_knn(
        X_fit: np.ndarray,
        Y_fit: np.ndarray,
        initial_sequence: np.ndarray,
        steps: int,
        input_features: List[str],
        target: Union[str, List[str]],
        n_trials: int = 50,
        cv_splits: int = 3,
        random_state: int = 42,
        verbose: bool = True
) -> np.ndarray:
    """
    使用 KNN 模型进行多变量单任务预测（带 Optuna 超参数优化）

    改进方案：
    - Optuna 中使用 TimeSeriesSplit 在全体数据上做交叉验证
    - 最终模型使用全体数据训练
    - KNN 需要特征标准化
    """
    import optuna
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_squared_error
    from sklearn.preprocessing import StandardScaler
    from optuna.samplers import TPESampler

    if isinstance(target, str):
        target_list = [target]
    else:
        target_list = target

    if verbose:
        print("\n" + "=" * 60)
        print("KNN 模型训练与预测（带 Optuna + TimeSeriesSplit）")
        print("=" * 60)
        print(f"拟合样本数: {X_fit.shape[0]}")
        print(f"历史窗口: {X_fit.shape[1]}")
        print(f"特征数: {X_fit.shape[2]}")
        print(f"目标数: {Y_fit.shape[2]}")
        print(f"预测步数: {steps}")
        print(f"Optuna 试验次数: {n_trials}")
        print(f"交叉验证折数: {cv_splits}")

    target_indices = [input_features.index(t) for t in target_list]

    # ============================================================
    # 1. 构造训练数据
    # ============================================================
    n_samples = X_fit.shape[0]
    history_len = X_fit.shape[1]
    n_features = X_fit.shape[2]
    n_targets = Y_fit.shape[2]

    X = X_fit.reshape(n_samples, -1)
    Y = Y_fit[:, 0, :]

    if verbose:
        print(f"训练数据 X 形状: {X.shape}")
        print(f"训练数据 Y 形状: {Y.shape}")

    # ============================================================
    # 2. KNN 需要特征标准化（在全体数据上）
    # ============================================================
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if verbose:
        print(f"特征标准化完成")

    # ============================================================
    # 3. 定义 Optuna 目标函数
    # ============================================================
    def objective(trial):
        """Optuna 目标函数：在全体数据上使用 TimeSeriesSplit 交叉验证"""
        n_neighbors = trial.suggest_int('n_neighbors', 2, 30)
        weights = trial.suggest_categorical('weights', ['uniform', 'distance'])
        p = trial.suggest_int('p', 1, 2)

        model = KNeighborsRegressor(
            n_neighbors=n_neighbors,
            weights=weights,
            p=p,
            n_jobs=-1
        )

        tscv = TimeSeriesSplit(n_splits=cv_splits)
        cv_scores = []

        for train_idx, val_idx in tscv.split(X_scaled):
            X_cv_train, X_cv_val = X_scaled[train_idx], X_scaled[val_idx]
            Y_cv_train, Y_cv_val = Y[train_idx], Y[val_idx]

            model.fit(X_cv_train, Y_cv_train)
            Y_cv_pred = model.predict(X_cv_val)
            mse = mean_squared_error(Y_cv_val, Y_cv_pred)
            cv_scores.append(mse)

        return np.mean(cv_scores)

    # ============================================================
    # 4. Optuna 优化
    # ============================================================
    if verbose:
        print(f"\n开始 Optuna 超参数优化...")
        print("=" * 50)

    sampler = TPESampler(seed=random_state)
    study = optuna.create_study(direction='minimize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=verbose)

    best_params = study.best_params

    if verbose:
        print("\n" + "=" * 50)
        print("Optuna 优化完成！")
        print(f"  最优参数: {best_params}")
        print(f"  最优交叉验证 MSE: {study.best_value:.6f}")

    # ============================================================
    # 5. 使用最优参数在全体数据上训练最终模型
    # ============================================================
    if verbose:
        print(f"\n使用最优参数在全体数据 ({X_scaled.shape[0]} 个样本) 上训练最终模型...")

    final_model = KNeighborsRegressor(
        n_neighbors=best_params['n_neighbors'],
        weights=best_params['weights'],
        p=best_params['p'],
        n_jobs=-1
    )

    final_model.fit(X_scaled, Y)

    if verbose:
        print(f"最终模型训练完成")

    # ============================================================
    # 6. 单步自回归预测
    # ============================================================
    if verbose:
        print(f"\n开始单步自回归预测...")

    current_input = initial_sequence.flatten().reshape(1, -1)
    predictions = []

    for step in range(steps):
        current_input_scaled = scaler.transform(current_input)
        pred = final_model.predict(current_input_scaled)
        next_step_pred = pred[0]
        predictions.append(next_step_pred)

        if verbose and (step + 1) % 10 == 0:
            print(f"  已预测 {step + 1}/{steps} 步")

        if step < steps - 1:
            current_input = np.hstack([
                current_input[:, n_features:],
                next_step_pred.reshape(1, -1)
            ])

    # ============================================================
    # 7. 提取目标变量预测值
    # ============================================================
    predictions = np.array(predictions)

    if len(target_indices) == 1:
        target_predictions = predictions[:, target_indices[0]]
    else:
        target_predictions = predictions[:, target_indices]

    if verbose:
        print(f"\n预测完成")
        if len(target_indices) == 1:
            print(f"目标变量 ({target_list[0]}) 预测值 (前10步): {target_predictions[:10]}")
        else:
            print(f"目标变量 ({target_list}) 预测值形状: {target_predictions.shape}")

    return target_predictions


def train_and_predict_plsr(
        X_fit: np.ndarray,
        Y_fit: np.ndarray,
        initial_sequence: np.ndarray,
        steps: int,
        input_features: List[str],
        target: Union[str, List[str]],
        n_trials: int = 50,
        cv_splits: int = 3,
        random_state: int = 42,
        verbose: bool = True
) -> np.ndarray:
    """
    使用 PLSR (偏最小二乘回归) 模型进行多变量单任务预测（带 Optuna 超参数优化）

    改进方案：
    - Optuna 中使用 TimeSeriesSplit 在全体数据上做交叉验证
    - 最终模型使用全体数据训练
    - PLSR 需要特征和目标标准化
    """
    import optuna
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_squared_error
    from sklearn.preprocessing import StandardScaler
    from optuna.samplers import TPESampler

    if isinstance(target, str):
        target_list = [target]
    else:
        target_list = target

    if verbose:
        print("\n" + "=" * 60)
        print("PLSR 模型训练与预测（带 Optuna + TimeSeriesSplit）")
        print("=" * 60)
        print(f"拟合样本数: {X_fit.shape[0]}")
        print(f"历史窗口: {X_fit.shape[1]}")
        print(f"特征数: {X_fit.shape[2]}")
        print(f"目标数: {Y_fit.shape[2]}")
        print(f"预测步数: {steps}")
        print(f"Optuna 试验次数: {n_trials}")
        print(f"交叉验证折数: {cv_splits}")

    target_indices = [input_features.index(t) for t in target_list]

    # ============================================================
    # 1. 构造训练数据
    # ============================================================
    n_samples = X_fit.shape[0]
    history_len = X_fit.shape[1]
    n_features = X_fit.shape[2]
    n_targets = Y_fit.shape[2]

    X = X_fit.reshape(n_samples, -1)
    Y = Y_fit[:, 0, :]

    if verbose:
        print(f"训练数据 X 形状: {X.shape}")
        print(f"训练数据 Y 形状: {Y.shape}")

    # ============================================================
    # 2. PLSR 需要特征和目标标准化（在全体数据上）
    # ============================================================
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()

    X_scaled = scaler_X.fit_transform(X)
    Y_scaled = scaler_Y.fit_transform(Y)

    if verbose:
        print(f"特征和目标标准化完成")

    # ============================================================
    # 3. 定义 Optuna 目标函数
    # ============================================================
    def objective(trial):
        """Optuna 目标函数：在全体数据上使用 TimeSeriesSplit 交叉验证"""
        n_components = trial.suggest_int('n_components', 1, min(20, X_scaled.shape[1]))
        max_iter = trial.suggest_int('max_iter', 500, 2000, step=500)

        model = PLSRegression(
            n_components=n_components,
            max_iter=max_iter,
            scale=False  # 已手动标准化
        )

        tscv = TimeSeriesSplit(n_splits=cv_splits)
        cv_scores = []

        for train_idx, val_idx in tscv.split(X_scaled):
            X_cv_train, X_cv_val = X_scaled[train_idx], X_scaled[val_idx]
            Y_cv_train, Y_cv_val = Y_scaled[train_idx], Y_scaled[val_idx]

            model.fit(X_cv_train, Y_cv_train)
            Y_cv_pred = model.predict(X_cv_val)
            mse = mean_squared_error(Y_cv_val, Y_cv_pred)
            cv_scores.append(mse)

        return np.mean(cv_scores)

    # ============================================================
    # 4. Optuna 优化
    # ============================================================
    if verbose:
        print(f"\n开始 Optuna 超参数优化...")
        print("=" * 50)

    sampler = TPESampler(seed=random_state)
    study = optuna.create_study(direction='minimize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=verbose)

    best_params = study.best_params

    if verbose:
        print("\n" + "=" * 50)
        print("Optuna 优化完成！")
        print(f"  最优参数: {best_params}")
        print(f"  最优交叉验证 MSE: {study.best_value:.6f}")

    # ============================================================
    # 5. 使用最优参数在全体数据上训练最终模型
    # ============================================================
    if verbose:
        print(f"\n使用最优参数在全体数据 ({X_scaled.shape[0]} 个样本) 上训练最终模型...")

    final_model = PLSRegression(
        n_components=best_params['n_components'],
        max_iter=best_params['max_iter'],
        scale=False
    )

    final_model.fit(X_scaled, Y_scaled)

    if verbose:
        print(f"最终模型训练完成")

    # ============================================================
    # 6. 单步自回归预测
    # ============================================================
    if verbose:
        print(f"\n开始单步自回归预测...")

    current_input = initial_sequence.flatten().reshape(1, -1)
    predictions = []

    for step in range(steps):
        current_input_scaled = scaler_X.transform(current_input)
        pred_scaled = final_model.predict(current_input_scaled)
        pred = scaler_Y.inverse_transform(pred_scaled)
        next_step_pred = pred[0]
        predictions.append(next_step_pred)

        if verbose and (step + 1) % 10 == 0:
            print(f"  已预测 {step + 1}/{steps} 步")

        if step < steps - 1:
            current_input = np.hstack([
                current_input[:, n_features:],
                next_step_pred.reshape(1, -1)
            ])

    # ============================================================
    # 7. 提取目标变量预测值
    # ============================================================
    predictions = np.array(predictions)

    if len(target_indices) == 1:
        target_predictions = predictions[:, target_indices[0]]
    else:
        target_predictions = predictions[:, target_indices]

    if verbose:
        print(f"\n预测完成")
        if len(target_indices) == 1:
            print(f"目标变量 ({target_list[0]}) 预测值 (前10步): {target_predictions[:10]}")
        else:
            print(f"目标变量 ({target_list}) 预测值形状: {target_predictions.shape}")

    return target_predictions




def evaluate_predictions(
    predictions_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
    verbose: bool = True
) -> dict[str, dict[str, float]]:
    """
    评估多个模型的预测结果

    Args:
        predictions_dict: 模型预测字典，格式 {model_name: predictions}
                         predictions 形状为 (steps,) 或 (steps, n_targets)
        y_true: 真实值，形状 (steps,) 或 (steps, n_targets)
        verbose: 是否打印详细信息

    Returns:
        Dict: 每个模型的评估指标，格式 {model_name: {'mae': float, 'mse': float, 'mape': float}}
    """
    results = {}

    if verbose:
        print("\n" + "=" * 60)
        print("模型预测评估结果")
        print("=" * 60)
        print(f"真实值形状: {y_true.shape}")
        print(f"评估模型数: {len(predictions_dict)}")

    for model_name, y_pred in predictions_dict.items():
        # 确保预测值和真实值形状一致
        if y_pred.shape != y_true.shape:
            # 如果是单目标预测，但真实值是多维，尝试降维
            if y_pred.ndim == 1 and y_true.ndim == 2 and y_true.shape[1] == 1:
                y_true_flat = y_true.flatten()
                y_pred_flat = y_pred
            elif y_pred.ndim == 2 and y_true.ndim == 1:
                # 如果预测值是多维但真实值是1维，取预测值的第一个目标
                y_pred_flat = y_pred[:, 0]
                y_true_flat = y_true
            else:
                raise ValueError(
                    f"模型 '{model_name}' 预测值形状 {y_pred.shape} 与真实值形状 {y_true.shape} 不匹配"
                )
        else:
            y_pred_flat = y_pred
            y_true_flat = y_true

        # 处理多维情况：如果是多维，展平后计算（或取第一个目标）
        if y_true_flat.ndim > 1 and y_true_flat.shape[1] > 1:
            # 多目标情况：按目标分别计算，然后平均
            mae_list, mse_list, mape_list = [], [], []
            for i in range(y_true_flat.shape[1]):
                y_true_col = y_true_flat[:, i]
                y_pred_col = y_pred_flat[:, i]
                mae_list.append(mean_absolute_error(y_true_col, y_pred_col))
                mse_list.append(mean_squared_error(y_true_col, y_pred_col))
                mape_list.append(mean_absolute_percentage_error(y_true_col, y_pred_col))
            mae = np.mean(mae_list)
            mse = np.mean(mse_list)
            mape = np.mean(mape_list)
        else:
            # 单目标情况
            if y_true_flat.ndim > 1:
                y_true_flat = y_true_flat.flatten()
            if y_pred_flat.ndim > 1:
                y_pred_flat = y_pred_flat.flatten()

            mae = mean_absolute_error(y_true_flat, y_pred_flat)
            mse = mean_squared_error(y_true_flat, y_pred_flat)
            mape = mean_absolute_percentage_error(y_true_flat, y_pred_flat)

        results[model_name] = {
            'mae': mae,
            'mse': mse,
            'mape': mape
        }

        if verbose:
            print(f"\n--- {model_name} ---")
            print(f"  MAE:  {mae:.4f}")
            print(f"  MSE:  {mse:.4f}")
            print(f"  MAPE: {mape:.2f}%")

    # 打印排名
    if verbose and len(results) > 1:
        print("\n" + "=" * 60)
        print("模型排名")
        print("=" * 60)

        # 按 MSE 排序
        sorted_models = sorted(results.items(), key=lambda x: x[1]['mse'])
        print("按 MSE (越小越好) 排名:")
        for i, (name, metrics) in enumerate(sorted_models, 1):
            print(f"  {i}. {name}: {metrics['mse']:.4f}")

        # 按 MAPE 排序
        sorted_models_mape = sorted(results.items(), key=lambda x: x[1]['mape'])
        print("\n按 MAPE (越小越好) 排名:")
        for i, (name, metrics) in enumerate(sorted_models_mape, 1):
            print(f"  {i}. {name}: {metrics['mape']:.2f}%")

    return results




# ============================================================
# 2. 主函数：运行三个模型并评估
# ============================================================

def run_model_comparison(
    csv_path: str,
    save_dir: str = "data_cache",
    n_trials: int = 30,
    verbose: bool = True
) -> dict[str, Any]:
    """
    运行所有模型进行预测并评估（包括统计模型和机器学习模型）

    Args:
        csv_path: CSV文件路径
        save_dir: 保存目录
        n_trials: Optuna 试验次数
        verbose: 是否打印详细信息

    Returns:
        Dict: 包含所有模型的预测结果和评估结果
    """
    # ============================================================
    # 导入必要的模块
    # ============================================================
    from time_series_agent.config.default_config import input_columns, target_column

    print("=" * 80)
    print("多模型预测对比实验（统计模型 + 机器学习模型）")
    print("=" * 80)
    print(f"数据文件: {csv_path}")
    print(f"Optuna 试验次数: {n_trials}")

    # ============================================================
    # 1. 执行数据流程
    # ============================================================
    print("\n" + "=" * 60)
    print("步骤1: 执行数据流程")
    print("=" * 60)

    result = run_complete_flow(
        csv_path=csv_path,
        save_dir=save_dir,
        date_column="date",
        history_len=512,
        future_len=96,
        input_features=input_columns,
        target=target_column,
        fit_history_len=10,
        fit_future_len=1,
        fit_step=1
    )

    # ============================================================
    # 2. 获取预测所需数据
    # ============================================================
    X_fit = result['X_fit']
    Y_fit = result['Y_fit']
    last_sample_X = result['last_sample_X']

    # 使用最后10步作为初始序列
    initial_sequence = last_sample_X[-10:]  # (10, 7)

    print(f"\n预测输入数据:")
    print(f"  拟合样本集 X_fit: {X_fit.shape}")
    print(f"  拟合样本集 Y_fit: {Y_fit.shape}")
    print(f"  初始序列: {initial_sequence.shape}")

    # ============================================================
    # 3. 获取真实值（用于评估）
    # ============================================================
    test_df = result['test_data']
    y_true = test_df[target_column].values[-96:]

    print(f"\n真实值形状: {y_true.shape}")

    # ============================================================
    # 4. 运行所有模型
    # ============================================================
    predictions_dict = {}

    # # ============================================================
    # # 4.1 统计模型（使用 last_sample_X）
    # # ============================================================
    #
    # # --- VAR ---
    # print("\n" + "=" * 60)
    # print("运行 VAR 模型")
    # print("=" * 60)
    #
    # try:
    #     var_pred = train_and_predict_var(
    #         last_sample_X=last_sample_X,
    #         steps=96,
    #         input_features=input_columns,
    #         target=target_column,
    #         maxlags=10,
    #         criterion='aic'
    #     )
    #     predictions_dict['VAR'] = var_pred
    #     print(f"VAR 预测完成，预测值形状: {var_pred.shape}")
    # except Exception as e:
    #     print(f"VAR 模型预测失败: {e}")
    #     import traceback
    #     traceback.print_exc()
    #
    # # --- VECM ---
    # print("\n" + "=" * 60)
    # print("运行 VECM 模型")
    # print("=" * 60)
    #
    # try:
    #     vecm_pred = train_and_predict_vecm(
    #         last_sample_X=last_sample_X,
    #         steps=96,
    #         input_features=input_columns,
    #         target=target_column
    #     )
    #     predictions_dict['VECM'] = vecm_pred
    #     print(f"VECM 预测完成，预测值形状: {vecm_pred.shape}")
    # except Exception as e:
    #     print(f"VECM 模型预测失败: {e}")
    #     import traceback
    #     traceback.print_exc()

    # --- DFM ---
    print("\n" + "=" * 60)
    print("运行 DFM (动态因子模型)")
    print("=" * 60)

    try:
        dfm_pred = train_and_predict_dfm(
            last_sample_X=last_sample_X,
            steps=96,
            input_features=input_columns,
            target=target_column
        )
        predictions_dict['DFM'] = dfm_pred
        print(f"DFM 预测完成，预测值形状: {dfm_pred.shape}")
    except Exception as e:
        print(f"DFM 模型预测失败: {e}")
        import traceback
        traceback.print_exc()

    # # ============================================================
    # # 4.2 机器学习模型（使用 X_fit, Y_fit）
    # # ============================================================
    #
    # # --- Random Forest ---
    # print("\n" + "=" * 60)
    # print("运行 Random Forest 模型")
    # print("=" * 60)
    #
    # try:
    #     rf_pred = train_and_predict_rf(
    #         X_fit=X_fit,
    #         Y_fit=Y_fit,
    #         initial_sequence=initial_sequence,
    #         steps=96,
    #         input_features=input_columns,
    #         target=target_column,
    #         n_trials=n_trials,
    #         random_state=42,
    #         verbose=verbose
    #     )
    #     predictions_dict['Random Forest'] = rf_pred
    #     print(f"RF 预测完成，预测值形状: {rf_pred.shape}")
    # except Exception as e:
    #     print(f"RF 模型预测失败: {e}")
    #     import traceback
    #     traceback.print_exc()
    #
    # # --- KNN ---
    # print("\n" + "=" * 60)
    # print("运行 KNN 模型")
    # print("=" * 60)
    #
    # try:
    #     knn_pred = train_and_predict_knn(
    #         X_fit=X_fit,
    #         Y_fit=Y_fit,
    #         initial_sequence=initial_sequence,
    #         steps=96,
    #         input_features=input_columns,
    #         target=target_column,
    #         n_trials=n_trials,
    #         random_state=42,
    #         verbose=verbose
    #     )
    #     predictions_dict['KNN'] = knn_pred
    #     print(f"KNN 预测完成，预测值形状: {knn_pred.shape}")
    # except Exception as e:
    #     print(f"KNN 模型预测失败: {e}")
    #     import traceback
    #     traceback.print_exc()
    #
    # # --- PLSR ---
    # print("\n" + "=" * 60)
    # print("运行 PLSR 模型")
    # print("=" * 60)
    #
    # try:
    #     plsr_pred = train_and_predict_plsr(
    #         X_fit=X_fit,
    #         Y_fit=Y_fit,
    #         initial_sequence=initial_sequence,
    #         steps=96,
    #         input_features=input_columns,
    #         target=target_column,
    #         n_trials=n_trials,
    #         random_state=42,
    #         verbose=verbose
    #     )
    #     predictions_dict['PLSR'] = plsr_pred
    #     print(f"PLSR 预测完成，预测值形状: {plsr_pred.shape}")
    # except Exception as e:
    #     print(f"PLSR 模型预测失败: {e}")
    #     import traceback
    #     traceback.print_exc()

    # ============================================================
    # 5. 评估所有模型
    # ============================================================
    print("\n" + "=" * 60)
    print("评估所有模型")
    print("=" * 60)

    evaluation_results = evaluate_predictions(
        predictions_dict=predictions_dict,
        y_true=y_true,
        verbose=True
    )

    # ============================================================
    # 6. 返回结果
    # ============================================================
    return {
        'predictions': predictions_dict,
        'y_true': y_true,
        'evaluation': evaluation_results,
        'data_result': result
    }


def main():
    """主函数"""
    csv_path = "E:\python-project\MD_RAG_TS_Sci\dataset\ETTh1.csv"#
    save_dir = "data_cache"#/root/user/cs_tcci_zhongchuanxiong/MD_RAG_TS_Sci/dataset/ETTh1.csv

    if not os.path.exists(csv_path):
        print(f"数据文件不存在: {csv_path}")
        return

    # 运行模型对比
    results = run_model_comparison(
        csv_path=csv_path,
        save_dir=save_dir,
        n_trials=30,  # 减少试验次数以加快运行
        verbose=True
    )

    # ============================================================
    # 打印最终结果汇总
    # ============================================================
    print("\n" + "=" * 80)
    print("最终结果汇总")
    print("=" * 80)

    print("\n各模型预测结果对比:")
    for model_name, metrics in results['evaluation'].items():
        print(f"\n--- {model_name} ---")
        print(f"  MAE:  {metrics['mae']:.4f}")
        print(f"  MSE:  {metrics['mse']:.4f}")
        print(f"  MAPE: {metrics['mape']:.2f}%")

    return results


if __name__ == "__main__":
    main()





