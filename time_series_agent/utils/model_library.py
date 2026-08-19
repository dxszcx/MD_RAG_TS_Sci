"""
时间序列预测Agent系统 - 模型库模块（多变量版本）
包含所有时间序列预测模型的实现函数
支持多变量预测单变量（多变量输入，单变量输出）
使用现成开源库实现自动搜索
"""
import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, List, Optional, Tuple
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical
import warnings
import os

warnings.filterwarnings('ignore')

from time_series_agent.utils.logger import logger

from time_series_agent.config.configs import Public_Config,Model_Params_Config

os.environ["PL_LOGGING_LEVEL"] = "ERROR"

for _name in [
    "pytorch_lightning",
    "pytorch_lightning.utilities.rank_zero",
    "pytorch_lightning.accelerators.cuda",
    "lightning",
    "lightning.pytorch",
    "lightning.pytorch.utilities.rank_zero",
    "lightning.pytorch.accelerators.cuda",
]:
    _lg = logging.getLogger(_name)
    _lg.setLevel(logging.ERROR)
    _lg.propagate = False


def _build_sliding_window_samples(
    df: pd.DataFrame,
    feature_cols: List[str],
    fit_history_len: int = 10,
    fit_future_len: int = 1,
    fit_step: int = 1,
):
    """
    从 DataFrame 构造 3D 滑动窗口样本 (X_fit, Y_fit, initial_sequence)

    Returns:
        X_fit: (n_samples, fit_history_len, n_features)
        Y_fit: (n_samples, fit_future_len, n_features)
        initial_sequence: (1, fit_history_len, n_features)
    """
    feature_cols = [c for c in feature_cols if c in df.columns]
    values = df[feature_cols].values
    total_len = len(values)

    X_list, Y_list = [], []
    max_start = total_len - fit_history_len - fit_future_len + 1
    if max_start <= 0:
        # 数据不足：使用全部数据作为一个样本的 initial_sequence，X/Y 构造极小
        if total_len >= fit_history_len:
            init = values[-fit_history_len:].reshape(1, fit_history_len, len(feature_cols))
            X = np.zeros((1, fit_history_len, len(feature_cols)))
            X[0] = init
            Y = np.zeros((1, fit_future_len, len(feature_cols)))
            return X, Y, init
        else:
            pad = np.zeros((fit_history_len - total_len, len(feature_cols)))
            padded = np.vstack([pad, values])
            init = padded.reshape(1, fit_history_len, len(feature_cols))
            X = padded.reshape(1, fit_history_len, len(feature_cols))
            Y = np.zeros((1, fit_future_len, len(feature_cols)))
            return X, Y, init

    for i in range(0, max_start, fit_step):
        hist = values[i:i + fit_history_len]
        fut = values[i + fit_history_len:i + fit_history_len + fit_future_len]
        X_list.append(hist)
        Y_list.append(fut)

    X_fit = np.array(X_list)
    Y_fit = np.array(Y_list)

    initial_sequence = values[-fit_history_len:].reshape(1, fit_history_len, len(feature_cols))
    return X_fit, Y_fit, initial_sequence


# -------------------- 1. VAR (从 test_model.py train_and_predict_var 迁移) --------------------
def _train_and_predict_var_core(
    last_sample_X: np.ndarray,
    steps: int,
    input_features: List[str],
    target: List[str],
    maxlags: int ,
    criterion: str ,
) -> np.ndarray:
    from statsmodels.tsa.api import VAR

    data = pd.DataFrame(last_sample_X, columns=input_features)
    model = VAR(data)
    try:
        model_selector = model.select_order(maxlags=maxlags)
        selected_lags = getattr(model_selector, criterion)
        if selected_lags is None or selected_lags <= 0:
            selected_lags = Model_Params_Config['var_selected_order']
            logger(f"var自动选阶不合理，使用默认值 {selected_lags}")
        logger(f"var自动选阶结果: {selected_lags}")
    except Exception as e:
        logger("VAR自动选阶失败，使用配置的默认滞后阶数: %s", e)
        selected_lags = Model_Params_Config['var_selected_order']

    var_model = VAR(data)
    fitted_model = var_model.fit(maxlags=selected_lags)

    k_ar = fitted_model.k_ar
    last_window = data.values[-k_ar:]
    forecast = fitted_model.forecast(last_window, steps=steps)
    target_indices = [input_features.index(t) for t in target]
    if len(target_indices) == 1:
        return forecast[:, target_indices[0]]
    return forecast[:, target_indices]


def predict_var(df: pd.DataFrame, horizon: int) -> List[float]:
    """VAR模型预测（新实现：基于test_model.py的train_and_predict_var，多变量直接拟合）"""
    try:
        model_df = df
        if len(model_df) < 15:
            raise ValueError(f"VAR数据不足(<15)，当前 {len(model_df)}")

        last_sample_X = model_df.values.astype(np.float64)
        maxlags = Model_Params_Config['var_maxlags']
        criterion = Model_Params_Config['var_criterion']

        pred = _train_and_predict_var_core(
            last_sample_X=last_sample_X,
            steps=horizon,
            input_features=Public_Config['input_columns'],
            target=[Public_Config['target_column']],
            maxlags=maxlags,
            criterion=criterion,
        )
        return np.asarray(pred).flatten().tolist()
    except ImportError:
        raise RuntimeError("statsmodels未安装，请安装: pip install statsmodels")
    except Exception as e:
        print(f"[错误-VAR预测失败] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"VAR模型预测失败: {e}") from e


# -------------------- 2. VECM (从 test_model.py train_and_predict_vecm 迁移) --------------------
def _train_and_predict_vecm_core(
    last_sample_X: np.ndarray,
    steps: int,
    input_features: List[str],
    target: List[str],
    maxlags: int,
    deterministic_list: List[str],
    criterion_list: List[str],
    signif: float,
) -> np.ndarray:
    from statsmodels.tsa.vector_ar.vecm import VECM, select_order, select_coint_rank

    target_indices = [input_features.index(t) for t in target]
    data = last_sample_X
    n_vars = data.shape[1]

    best_metric = -np.inf
    best_model = None

    rank_cache = {}
    det_order_map = {"n": -1, "ci": 0, "co": 0, "li": 1, "lo": 1}

    for det in deterministic_list:
        try:
            order_result = select_order(data, maxlags=maxlags, deterministic=det)
        except Exception as e:
            logger(f"VECM select_order 失败 (det={det}): {type(e).__name__}: {e}，跳过此det")
            continue
        
        selected_orders = order_result.selected_orders
        for crit in criterion_list:
            lag_var = selected_orders.get(crit)
            if lag_var is None:
                logger(f"VECM (det={det}, crit={crit}) 未找到最优滞后阶数，跳过此配置")
                continue
            
            k_ar_diff = max(lag_var - 1, 1)
            cache_key = (det, k_ar_diff)
            
            if cache_key in rank_cache:
                rank = rank_cache[cache_key]
            else:
                try:
                    det_order = det_order_map.get(det, 0)
                    rank_result = select_coint_rank(
                        data, det_order=det_order, k_ar_diff=k_ar_diff, signif=signif
                    )
                    rank = min(rank_result.rank, n_vars - 1)
                    rank_cache[cache_key] = rank
                except Exception as e:
                    logger(f"VECM 协整秩计算失败 (det={det}, k_ar_diff={k_ar_diff}): {type(e).__name__}: {e}，跳过此配置")
                    continue

            try:
                model = VECM(data, k_ar_diff=k_ar_diff, coint_rank=rank, deterministic=det)
                fitted = model.fit()
                metric = fitted.llf
                if metric > best_metric:
                    best_metric = metric
                    best_model = fitted
            except Exception as e:
                logger(f"VECM 模型拟合失败 (det={det}, k_ar_diff={k_ar_diff}, rank={rank}): {type(e).__name__}: {e}，跳过此配置")
                continue

    if best_model is None:
        raise ValueError("所有 VECM 配置均失败")

    forecast = best_model.predict(steps=steps)
    if len(target_indices) == 1:
        return forecast[:, target_indices[0]]
    return forecast[:, target_indices]


def predict_vecm(df: pd.DataFrame, horizon: int) -> List[float]:
    """VECM向量误差修正模型预测"""
    try:
        model_df = df
        if len(model_df) < 25:
            raise ValueError(f"VECM数据不足(<25)，当前 {len(model_df)}")

        last_sample_X = model_df.values.astype(np.float64)
        maxlags = Model_Params_Config['vecm_maxlags']

        pred = _train_and_predict_vecm_core(
            last_sample_X=last_sample_X,
            steps=horizon,
            input_features=model_df.columns.tolist(),
            target=[Public_Config['target_column']],
            maxlags=maxlags,
            signif=Model_Params_Config['vecm_signif'],
            deterministic_list=Model_Params_Config['vecm_deterministic_list'],
            criterion_list=Model_Params_Config['vecm_criterion_list'],
        )
        return np.asarray(pred).flatten().tolist()
    except ImportError:
        raise RuntimeError("statsmodels未安装，请安装: pip install statsmodels")
    except Exception as e:
        print(f"[错误-VECM预测失败] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"VECM模型预测失败: {e}") from e


# -------------------- 3. DFM (从 test_model.py train_and_predict_dfm 迁移) --------------------
def _train_and_predict_dfm_core(
    last_sample_X: np.ndarray,
    steps: int,
    input_features: List[str],
    target: List[str],
    n_trials: int,
    random_state: int ,
) -> np.ndarray:
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
    from sklearn.preprocessing import StandardScaler

    try:
        import optuna
        from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
        from optuna.samplers import TPESampler
    except ImportError as e:
        raise RuntimeError(f"DFM依赖缺失: {e}")

    target_indices = [input_features.index(t) for t in target]
    scaler = StandardScaler()
    data = scaler.fit_transform(last_sample_X)

    def evaluate_model_aic(k_factors, factor_order, error_order, error_cov_type):
        model = DynamicFactor(
            endog=data,
            k_factors=k_factors,
            factor_order=factor_order,
            error_order=error_order,
            error_cov_type=error_cov_type,
        )
        fitted = model.fit(method='powell', maxiter=80, disp=False)
        return fitted.aic, fitted

    def objective(trial):
        k_factors = trial.suggest_int('k_factors', 1, min(3, data.shape[1] - 1))
        factor_order = trial.suggest_int('factor_order', 1, 3)
        error_order = trial.suggest_int('error_order', 0, 2)
        error_cov_type = trial.suggest_categorical('error_cov_type', ['diagonal'])
    
        try:
            aic, _ = evaluate_model_aic(k_factors, factor_order, error_order, error_cov_type)
            return aic
        except Exception as e:
            # 返回一个很大的AIC值，表示该配置无效
            return 1e10 

    sampler = TPESampler(seed=random_state)
    study = optuna.create_study(direction='minimize', sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False, gc_after_trial=True)

    best_params = study.best_params
    _, final_model = evaluate_model_aic(
        best_params['k_factors'], best_params['factor_order'],
        best_params['error_order'], best_params['error_cov_type'],
    )

    forecast_result = final_model.get_forecast(steps=steps)
    forecast = forecast_result.predicted_mean
    dfm_predictions = forecast.values if hasattr(forecast, 'values') else forecast
    prediction = scaler.inverse_transform(dfm_predictions)

    if len(target_indices) == 1:
        return prediction[:, target_indices[0]]
    return prediction[:, target_indices]


def predict_dfm(df: pd.DataFrame, params: dict[str, Any], horizon: int) -> List[float]:
    """DFM动态因子模型预测（test_model.py迁移版：Optuna搜索超参）"""
    try:
        model_df = df
        if len(model_df) < 30:
            raise ValueError(f"DFM数据不足(<30)，当前 {len(model_df)}")

        last_sample_X = model_df.values.astype(np.float64)
        n_trials = Model_Params_Config['n_trials']
        pred = _train_and_predict_dfm_core(
            last_sample_X=last_sample_X,
            steps=horizon,
            input_features=model_df.columns.tolist(),
            target=[Public_Config['target_column']],
            n_trials=n_trials,
        )
        return np.asarray(pred).flatten().tolist()
    except ImportError as e:
        print(f"[错误-DFM依赖缺失] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"DFM依赖缺失: {e}") from e
    except Exception as e:
        print(f"[错误-DFM预测失败] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"DFM模型预测失败: {e}") from e


# -------------------- 4. RandomForest (从 test_model.py train_and_predict_rf 迁移) --------------------
def _train_and_predict_rf_core(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    initial_sequence: np.ndarray,
    steps: int,
    input_features: List[str],
    target: List[str],
    n_trials: int ,
    cv_splits: int ,
    random_state: int ,
) -> np.ndarray:
    try:
        import optuna
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import mean_squared_error
        from optuna.samplers import TPESampler
    except ImportError as e:
        raise RuntimeError(f"RF依赖缺失: {e}")

    target_indices = [input_features.index(t) for t in target]

    n_samples = X_fit.shape[0]
    n_features = X_fit.shape[2]
    X = X_fit.reshape(n_samples, -1)
    Y = Y_fit[:, 0, :]

    def objective(trial):
        n_estimators = trial.suggest_int('n_estimators', 50, 300, step=50)
        max_depth = trial.suggest_int('max_depth', 4, 15)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 5)
        max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', None])

        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth ,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            n_jobs=-1,
        )

        tscv = TimeSeriesSplit(n_splits=cv_splits)
        cv_scores = []
        for train_idx, val_idx in tscv.split(X):
            model.fit(X[train_idx], Y[train_idx])
            Y_cv_pred = model.predict(X[val_idx])
            cv_scores.append(mean_squared_error(Y[val_idx], Y_cv_pred))
        return float(np.mean(cv_scores))

    try:
        import optuna as _o
        sampler = TPESampler(seed=random_state)
        study = _o.create_study(direction='minimize', sampler=sampler)
        _o.logging.set_verbosity(_o.logging.WARNING)
        study.optimize(objective, n_trials=min(n_trials, n_samples * cv_splits // 3),
                       show_progress_bar=False, gc_after_trial=True)
        best_params = study.best_params
    except Exception:
        raise RuntimeError(f"RF模型训练失败: {e}")

    final_model = RandomForestRegressor(
        n_estimators=best_params['n_estimators'],
        max_depth=best_params['max_depth'] ,
        min_samples_split=best_params['min_samples_split'],
        min_samples_leaf=best_params['min_samples_leaf'],
        max_features=best_params['max_features'],
        random_state=random_state,
        n_jobs=-1,
    )
    final_model.fit(X, Y)

    current_input = initial_sequence.flatten().reshape(1, -1)
    predictions = []
    for step in range(steps):
        pred = final_model.predict(current_input)
        next_step_pred = pred[0]
        predictions.append(next_step_pred)
        if step < steps - 1:
            current_input = np.hstack([
                current_input[:, n_features:],
                np.array(next_step_pred).reshape(1, -1),
            ])

    predictions = np.array(predictions)
    if len(target_indices) == 1:
        return predictions[:, target_indices[0]]
    return predictions[:, target_indices]


def predict_random_forest(df: pd.DataFrame, horizon: int) -> List[float]:
    """随机森林RF（新实现：test_model.py迁移版，构造滑动窗口样本+Optuna+TimeSeriesSplit）"""
    try:
        model_df = df
        if len(model_df) < 25:
            raise ValueError(f"RF数据不足(<25)，当前 {len(model_df)}")

        X_fit, Y_fit, init_seq = _build_sliding_window_samples(
            model_df, feature_cols=Public_Config['input_columns']
        )
        n_trials = Model_Params_Config['n_trials']
        cv_splits = Model_Params_Config['cv_splits']
        random_state = Public_Config['random_seed']
        
        pred = _train_and_predict_rf_core(
            X_fit=X_fit, Y_fit=Y_fit, initial_sequence=init_seq,
            steps=horizon, input_features=Public_Config['input_columns'],
            target=[Public_Config['target_column']],
            n_trials=n_trials, cv_splits=cv_splits, random_state=random_state,
        )
        return np.asarray(pred).flatten().tolist()
    except Exception as e:
        print(f"[错误-RandomForest预测失败] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"RandomForest模型预测失败: {e}") from e


# -------------------- 5. KNN (从 test_model.py train_and_predict_knn 迁移) --------------------
def _train_and_predict_knn_core(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    initial_sequence: np.ndarray,
    steps: int,
    input_features: List[str],
    target: List[str],
    n_trials: int,
    cv_splits: int,
    random_state: int,
) -> np.ndarray:
    try:
        import optuna
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import mean_squared_error
        from sklearn.preprocessing import StandardScaler
        from optuna.samplers import TPESampler
    except ImportError as e:
        raise RuntimeError(f"KNN依赖缺失: {e}")

    target_indices = [input_features.index(t) for t in target]
    n_samples = X_fit.shape[0]
    n_features = X_fit.shape[2]
    X = X_fit.reshape(n_samples, -1)
    Y = Y_fit[:, 0, :]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    def objective(trial):
        n_neighbors = trial.suggest_int('n_neighbors', 2, min(20, max(2, n_samples - 2)))
        weights = trial.suggest_categorical('weights', ['uniform', 'distance'])
        p = trial.suggest_int('p', 1, 2)
        model = KNeighborsRegressor(
            n_neighbors=n_neighbors, weights=weights, p=p, n_jobs=-1,
        )
        tscv = TimeSeriesSplit(n_splits=cv_splits)
        cv_scores = []
        for train_idx, val_idx in tscv.split(X_scaled):
            model.fit(X_scaled[train_idx], Y[train_idx])
            cv_scores.append(mean_squared_error(Y[val_idx], model.predict(X_scaled[val_idx])))
        return float(np.mean(cv_scores))

    try:
        import optuna as _o
        sampler = TPESampler(seed=random_state)
        study = _o.create_study(direction='minimize', sampler=sampler)
        _o.logging.set_verbosity(_o.logging.WARNING)
        study.optimize(objective, n_trials=min(n_trials, max(2, n_samples * cv_splits // 3)),
                       show_progress_bar=False, gc_after_trial=True)
        best_params = study.best_params
    except Exception:
        raise RuntimeError("Optuna优化KNN模型失败")

    final_model = KNeighborsRegressor(
        n_neighbors=best_params['n_neighbors'],
        weights=best_params['weights'],
        p=best_params['p'],
        n_jobs=-1,
    )
    final_model.fit(X_scaled, Y)

    current_input = initial_sequence.flatten().reshape(1, -1)
    predictions = []
    for step in range(steps):
        current_input_scaled = scaler.transform(current_input)
        pred = final_model.predict(current_input_scaled)
        next_step_pred = pred[0]
        predictions.append(next_step_pred)
        if step < steps - 1:
            current_input = np.hstack([
                current_input[:, n_features:],
                np.array(next_step_pred).reshape(1, -1),
            ])

    predictions = np.array(predictions)
    if len(target_indices) == 1:
        return predictions[:, target_indices[0]]
    return predictions[:, target_indices]


def predict_knn(df: pd.DataFrame, horizon: int) -> List[float]:
    """K近邻回归KNN（test_model.py迁移版）"""
    try:
        model_df = df
        if len(model_df) < 20:
            raise ValueError(f"KNN数据不足(<20)，当前 {len(model_df)}")

        X_fit, Y_fit, init_seq = _build_sliding_window_samples(
            model_df, feature_cols=Public_Config['input_columns']
        )
        n_trials = int(Model_Params_Config['n_trials'])
        cv_splits = int(Model_Params_Config['cv_splits'])


        pred = _train_and_predict_knn_core(
            X_fit=X_fit, Y_fit=Y_fit, initial_sequence=init_seq,
            steps=horizon, input_features=Public_Config['input_columns'],
            target=[Public_Config['target_column']],
            n_trials=n_trials, cv_splits= cv_splits, random_state=Public_Config['random_seed']
        )
        return np.asarray(pred).flatten().tolist()
    except Exception as e:
        print(f"[错误-KNN预测失败] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"KNN模型预测失败: {e}") from e


# -------------------- 6. PLSR (从 test_model.py train_and_predict_plsr 迁移) --------------------
def _train_and_predict_plsr_core(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    initial_sequence: np.ndarray,
    steps: int,
    input_features: List[str],
    target: List[str],
    n_trials: int,
    cv_splits: int,
    random_state: int,
) -> np.ndarray:
    try:
        import optuna
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import mean_squared_error
        from sklearn.preprocessing import StandardScaler
        from optuna.samplers import TPESampler
    except ImportError as e:
        raise RuntimeError(f"PLSR依赖缺失: {e}")

    target_indices = [input_features.index(t) for t in target]
    n_samples = X_fit.shape[0]
    n_features = X_fit.shape[2]
    X = X_fit.reshape(n_samples, -1)
    Y = Y_fit[:, 0, :]

    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    Y_scaled = scaler_Y.fit_transform(Y)

    max_comp = min(20, X_scaled.shape[1], max(1, X_scaled.shape[0] - 2))

    def objective(trial):
        n_components = trial.suggest_int('n_components', 1, max(1, max_comp))
        max_iter = trial.suggest_int('max_iter', 500, 1500, step=500)
        model = PLSRegression(n_components=n_components, max_iter=max_iter, scale=False)
        tscv = TimeSeriesSplit(n_splits=cv_splits)
        cv_scores = []
        for train_idx, val_idx in tscv.split(X_scaled):
            model.fit(X_scaled[train_idx], Y_scaled[train_idx])
            cv_scores.append(mean_squared_error(Y_scaled[val_idx], model.predict(X_scaled[val_idx])))
        return float(np.mean(cv_scores))

    try:
        import optuna as _o
        sampler = TPESampler(seed=random_state)
        study = _o.create_study(direction='minimize', sampler=sampler)
        _o.logging.set_verbosity(_o.logging.WARNING)
        study.optimize(objective, n_trials=min(n_trials, max(2, n_samples * cv_splits // 3)),
                       show_progress_bar=False, gc_after_trial=True)
        best_params = study.best_params
    except Exception:
        raise RuntimeError("Optuna优化PLSR模型失败")

    final_model = PLSRegression(
        n_components=best_params['n_components'],
        max_iter=best_params['max_iter'],
        scale=False,
    )
    final_model.fit(X_scaled, Y_scaled)

    current_input = initial_sequence.flatten().reshape(1, -1)
    predictions = []
    for step in range(steps):
        current_input_scaled = scaler_X.transform(current_input)
        pred_scaled = final_model.predict(current_input_scaled)
        pred = scaler_Y.inverse_transform(pred_scaled)
        next_step_pred = pred[0]
        predictions.append(next_step_pred)
        if step < steps - 1:
            current_input = np.hstack([
                current_input[:, n_features:],
                np.array(next_step_pred).reshape(1, -1),
            ])

    predictions = np.array(predictions)
    if len(target_indices) == 1:
        return predictions[:, target_indices[0]]
    return predictions[:, target_indices]


def predict_plsr(df: pd.DataFrame, horizon: int) -> List[float]:
    """PLSR偏最小二乘回归"""
    try:
        model_df = df
        if len(model_df) < 20:
            raise ValueError(f"PLSR数据不足(<20)，当前 {len(model_df)}")

        X_fit, Y_fit, init_seq = _build_sliding_window_samples(
            model_df, feature_cols=Public_Config['input_columns']
            )
        n_trials = Model_Params_Config['n_trials']
        cv_splits = Model_Params_Config['cv_splits']

        pred = _train_and_predict_plsr_core(
            X_fit=X_fit, Y_fit=Y_fit, initial_sequence=init_seq,
            steps=horizon, input_features=Public_Config['input_columns'],
            target=[Public_Config['target_column']],
            n_trials=n_trials, cv_splits=cv_splits, random_state=Public_Config['random_seed']
        )
        return np.asarray(pred).flatten().tolist()
    except Exception as e:
        print(f"[错误-PLSR预测失败] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"PLSR模型预测失败: {e}") from e

def predict_dlinear(df: pd.DataFrame, horizon: int) -> List[float]:
    """
    DLinear模型训练与预测函数。

    处理流程：
        1. 将完整DataFrame转换为连续TimeSeries
        2. 划分训练集和验证集
        3. 使用训练集拟合Scaler
        4. 创建DLinear模型
        5. 加载预训练最佳checkpoint
        6. 使用训练集 + 验证集进行二次训练
        7. EarlyStopping监控val_loss
        8. 加载二次训练后的最佳checkpoint
        9. 使用最新的input_chunk_length个历史点预测horizon步
        10. 反归一化并返回目标变量预测结果
    """

    try:
        import os
        import logging

        from darts import TimeSeries
        from darts.models import DLinearModel
        from darts.dataprocessing.transformers import Scaler
        from pytorch_lightning.callbacks.early_stopping import EarlyStopping
        import torch

        os.environ["PL_LOGGING_LEVEL"] = "ERROR"

        for logger_name in [
            "pytorch_lightning",
            "pytorch_lightning.utilities.rank_zero",
            "pytorch_lightning.accelerators.cuda",
            "lightning",
            "lightning.pytorch",
            "lightning.pytorch.utilities.rank_zero",
            "lightning.pytorch.accelerators.cuda",
            "darts.models.forecasting.torch_forecasting_model",
            "darts.utils.data.torch_datasets.training_dataset",
        ]:
            logging.getLogger(logger_name).setLevel(logging.ERROR)

        input_features = Public_Config['input_columns']
        target_column = Public_Config['target_column']
        model_name = Model_Params_Config['dlinear_model_name']
        work_dir = Model_Params_Config['work_dir']
        input_chunk_length = Model_Params_Config['input_chunk_length']
        output_chunk_length = Model_Params_Config['output_chunk_length']
        kernel_size = Model_Params_Config['dlinear_kernel_size']
        batch_size = Model_Params_Config['batch_size']
        n_epochs = Model_Params_Config['n_epochs']
        lr = Model_Params_Config['lr']
        val_split = Model_Params_Config['val_split']
        patience = Model_Params_Config['patience']
        random_state = Public_Config['random_seed']

        if df is None or len(df) == 0:
            raise ValueError("输入DataFrame为空")

        if horizon <= 0:
            raise ValueError(f"horizon必须大于0，当前={horizon}")

        if not input_features:
            raise ValueError("input_columns为空")

        missing_features = [col for col in input_features if col not in df.columns]
        if missing_features:
            raise ValueError(f"DataFrame缺少输入特征列: {missing_features}")

        if target_column not in df.columns:
            raise ValueError(f"DataFrame缺少目标变量列: {target_column}")

        min_required_length = input_chunk_length + output_chunk_length
        if len(df) < min_required_length:
            raise ValueError(
                f"DLinear数据不足。当前={len(df)}，至少需要={min_required_length}"
            )

        if not 0 < val_split < 1:
            raise ValueError(f"val_split必须在(0,1)之间，当前={val_split}")

        model_df = df[input_features].copy()
        values = np.asarray(model_df.values, dtype=np.float64)
        times = pd.date_range(start="2020-01-01", periods=len(values), freq="h")
        full_series = TimeSeries.from_times_and_values(
            times=times, values=values, columns=input_features
        )

        split_idx = int(len(full_series) * (1 - val_split))
        train_series = full_series[:split_idx]
        val_series = full_series[split_idx:]

        scaler = Scaler()
        train_scaled = scaler.fit_transform(train_series)
        val_scaled = scaler.transform(val_series)

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=patience,
            min_delta=1e-4,
            mode="min",
            verbose=False,
        )

        eval_model = DLinearModel(
            input_chunk_length=input_chunk_length,
            output_chunk_length=output_chunk_length,
            kernel_size=kernel_size,
            const_init=True,
            use_static_covariates=False,
            batch_size=batch_size,
            n_epochs=n_epochs,
            optimizer_kwargs={"lr": lr},
            loss_fn=torch.nn.MSELoss(),
            random_state=random_state,
            save_checkpoints=True,
            model_name=f"{model_name}_retrain",
            work_dir=work_dir,
            force_reset=True,
            pl_trainer_kwargs={
                "callbacks": [early_stopping],
                "enable_progress_bar": True,
                "enable_model_summary": False,
                "logger": False,
            },
        )

        try:
            eval_model.load_weights_from_checkpoint(
                model_name=model_name, work_dir=work_dir, best=True
            )
            print(f"✅ DLinear预训练权重加载成功: {model_name}")
        except Exception as e:
            raise RuntimeError(f"⚠️ 加载预训练权重失败: {e}") from e

        eval_model.fit(
            series=train_scaled,
            val_series=val_scaled,
            verbose=False,
            epochs=n_epochs,
        )

        try:
            eval_model.load_weights_from_checkpoint(
                model_name=f"{model_name}_retrain", work_dir=work_dir, best=True
            )
            print("✅ 已加载验证损失最小的模型权重")
        except Exception as e:
            raise RuntimeError(f"⚠️ 加载最佳检查点失败: {e}") from e

        latest_values = np.asarray(
            df[input_features].iloc[-input_chunk_length:].values,
            dtype=np.float64
        )
        latest_ts = TimeSeries.from_times_and_values(
            times=pd.date_range(
                start="2020-01-01", periods=input_chunk_length, freq="h"
            ),
            values=latest_values,
            columns=input_features
        )
        latest_scaled = scaler.transform(latest_ts)

        pred_scaled = eval_model.predict(
            n=horizon,
            series=latest_scaled,
            num_samples=1,
            batch_size=batch_size,
            verbose=False
        )

        pred_inverse = scaler.inverse_transform(pred_scaled)
        predictions_original = pred_inverse.values()
        target_indices = [input_features.index(target_column)]
        predictions = predictions_original[:, target_indices[0]]

        print(f"✅ DLinear预测完成，返回 {len(predictions)} 个预测值")
        return np.asarray(predictions).flatten().tolist()

    except ImportError as e:
        print(f"[错误-DLinear依赖缺失] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"DLinear依赖缺失，请安装darts和pytorch-lightning: {e}") from e
    except Exception as e:
        print(f"[错误-DLinear预测失败] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"DLinear模型预测失败: {e}") from e

def predict_rnn(df: pd.DataFrame, horizon: int) -> List[float]:
    """
    RNN/GRU模型训练与预测函数。

    处理流程：
        1. 将完整DataFrame转换为连续TimeSeries
        2. 划分训练集和验证集
        3. 使用训练集拟合Scaler
        4. 创建GRU模型
        5. 加载预训练最佳checkpoint
        6. 使用训练集 + 验证集进行二次训练
        7. EarlyStopping监控val_loss
        8. 加载二次训练后的最佳checkpoint
        9. 使用最新的input_chunk_length个历史点预测horizon步
        10. 反归一化并返回目标变量预测结果

    注意：
        不再使用：_build_sliding_window_samples()
        Darts会自动从连续TimeSeries中构造训练滑动窗口。
    """

    try:
        # ============================================================
        # 0. 导入依赖
        # ============================================================
        import os
        import logging
        import torch

        from darts import TimeSeries
        from darts.models import RNNModel
        from darts.dataprocessing.transformers import Scaler
        from pytorch_lightning.callbacks.early_stopping import EarlyStopping

        # ============================================================
        # 1. 日志设置
        # ============================================================
        os.environ["PL_LOGGING_LEVEL"] = "ERROR"

        for logger_name in [
            "pytorch_lightning",
            "pytorch_lightning.utilities.rank_zero",
            "pytorch_lightning.accelerators.cuda",
            "lightning",
            "lightning.pytorch",
            "lightning.pytorch.utilities.rank_zero",
            "lightning.pytorch.accelerators.cuda",
            "darts.models.forecasting.torch_forecasting_model",
            "darts.utils.data.torch_datasets.training_dataset",
        ]:
            logging.getLogger(logger_name).setLevel(logging.ERROR)

        # ============================================================
        # 2. 获取配置
        # ============================================================
        input_features = Public_Config[
            'input_columns'
        ]

        target_column = Public_Config[
            'target_column'
        ]

        model_name = Model_Params_Config[
            'rnn_model_name'
        ]

        work_dir = Model_Params_Config[
            'work_dir'
        ]

        input_chunk_length = Model_Params_Config[
            'input_chunk_length'
        ]

        output_chunk_length = Model_Params_Config[
            'output_chunk_length'
        ]

        hidden_dim = Model_Params_Config[
            'rnn_hidden_dim'
        ]

        n_rnn_layers = Model_Params_Config[
            'n_rnn_layers'
        ]

        dropout = Model_Params_Config[
            'rnn_dropout'
        ]

        batch_size = Model_Params_Config[
            'batch_size'
        ]

        n_epochs = Model_Params_Config[
            'n_epochs'
        ]

        lr = Model_Params_Config[
            'lr'
        ]

        val_split = Model_Params_Config[
            'val_split'
        ]

        patience = Model_Params_Config[
            'patience'
        ]

        random_state = Public_Config[
            'random_seed'
        ]

        # ============================================================
        # 3. 基础参数检查
        # ============================================================
        if df is None or len(df) == 0:
            raise ValueError(
                "输入DataFrame为空"
            )

        if horizon <= 0:
            raise ValueError(
                f"horizon必须大于0，当前={horizon}"
            )

        if not input_features:
            raise ValueError(
                "input_columns为空"
            )

        # 检查输入特征
        missing_features = [
            col
            for col in input_features
            if col not in df.columns
        ]

        if missing_features:
            raise ValueError(
                f"DataFrame缺少输入特征列: "
                f"{missing_features}"
            )

        # 检查目标列
        if target_column not in df.columns:
            raise ValueError(
                f"DataFrame缺少目标变量列: "
                f"{target_column}"
            )

        # ============================================================
        # 4. 检查数据长度
        #
        # Darts至少需要：
        #
        # input_chunk_length +
        # output_chunk_length
        #
        # 才能构造一个训练样本。
        # ============================================================
        min_required_length = (
            input_chunk_length +
            output_chunk_length
        )

        if len(df) < min_required_length:
            raise ValueError(
                f"RNN数据不足。"
                f"当前={len(df)}，"
                f"至少需要={min_required_length}"
            )

        # ============================================================
        # 5. 检查val_split
        # ============================================================
        if not 0 < val_split < 1:
            raise ValueError(
                f"val_split必须在(0,1)之间，"
                f"当前={val_split}"
            )

        # ============================================================
        # 6. 构造连续TimeSeries
        #
        # 这里非常重要：
        #
        # ❌ 不再：
        #
        # X_fit[i] + Y_fit[i]
        #       ↓
        # 11个点的TimeSeries
        #
        # ✅ 现在：
        #
        # 整个df
        #       ↓
        # 一个连续TimeSeries
        #
        # Darts自己生成滑动窗口。
        # ============================================================
        model_df = df[input_features].copy()

        values = np.asarray(
            model_df.values,
            dtype=np.float64
        )

        times = pd.date_range(
            start="2020-01-01",
            periods=len(values),
            freq="h"
        )

        full_series = TimeSeries.from_times_and_values(
            times=times,
            values=values,
            columns=input_features
        )

        # ============================================================
        # 7. 划分训练集 / 验证集
        #
        # 注意：
        # 现在划分的是连续时间序列，
        # 而不是滑动窗口样本。
        # ============================================================
        split_idx = int(
            len(full_series) * (1 - val_split)
        )

        train_length = split_idx
        val_length = len(full_series) - split_idx

        if train_length < min_required_length:
            raise ValueError(
                f"训练集太短："
                f"{train_length}，"
                f"至少需要{min_required_length}"
            )

        if val_length < min_required_length:
            raise ValueError(
                f"验证集太短："
                f"{val_length}，"
                f"至少需要{min_required_length}"
            )

        train_series = full_series[:split_idx]
        val_series = full_series[split_idx:]

        # ============================================================
        # 8. 数据归一化
        #
        # 只使用训练集fit Scaler，
        # 防止验证集信息泄漏。
        # ============================================================
        scaler = Scaler()

        train_scaled = scaler.fit_transform(train_series)

        val_scaled = scaler.transform(val_series)

        # ============================================================
        # 9. 创建EarlyStopping
        # ============================================================
        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=patience,
            min_delta=1e-4,
            mode="min",
            verbose=False,
        )

        # ============================================================
        # 10. 创建GRU模型
        # ============================================================
        eval_model = RNNModel(
            model="GRU",

            input_chunk_length=input_chunk_length,
            output_chunk_length=output_chunk_length,

            hidden_dim=hidden_dim,
            n_rnn_layers=n_rnn_layers,
            dropout=dropout,

            batch_size=batch_size,
            n_epochs=n_epochs,

            optimizer_kwargs={
                "lr": lr
            },

            loss_fn=torch.nn.MSELoss(),

            random_state=random_state,

            save_checkpoints=True,

            model_name=f"{model_name}_retrain",

            work_dir=work_dir,

            force_reset=True,

            pl_trainer_kwargs={
                "callbacks": [
                    early_stopping
                ],

                "enable_progress_bar": True,
                "enable_model_summary": False,
                "logger": False,
            },
        )

        # ============================================================
        # 11. 加载预训练最佳checkpoint
        # ============================================================
        try:

            eval_model.load_weights_from_checkpoint(
                model_name=model_name,
                work_dir=work_dir,
                best=True
            )

            print(
                f"✅ RNN预训练权重加载成功: "
                f"{model_name}"
            )

        except Exception as e:

            raise RuntimeError(
                f"⚠️ 加载预训练权重失败: {e}"
            ) from e

        # ============================================================
        # 12. 二次训练
        #
        # Darts现在会自动根据：
        #
        # input_chunk_length
        # output_chunk_length
        #
        # 从连续TimeSeries生成训练样本。
        # ============================================================
        print("=" * 80)
        print("开始RNN二次训练")
        print("=" * 80)

        eval_model.fit(
            series=train_scaled,
            val_series=val_scaled,
            verbose=False,
            epochs=n_epochs,
        )

        print(
            "✅ RNN二次训练完成"
        )

        # ============================================================
        # 13. 加载二次训练后的最佳checkpoint
        # ============================================================
        try:

            eval_model.load_weights_from_checkpoint(
                model_name=f"{model_name}_retrain",
                work_dir=work_dir,
                best=True
            )

            print(
                "✅ 已加载验证损失最小的模型权重"
            )

        except Exception as e:

            raise RuntimeError(
                f"⚠️ 加载最佳检查点失败: {e}"
            ) from e

        # ============================================================
        # 14. 构造预测输入
        #
        # 不需要initial_sequence。
        #
        # 直接从原始df最后取：
        #
        # input_chunk_length
        #
        # 个真实历史点。
        # ============================================================
        latest_values = np.asarray(
            df[input_features]
            .iloc[-input_chunk_length:]
            .values,
            dtype=np.float64
        )

        if len(latest_values) != input_chunk_length:
            raise ValueError(
                f"预测历史数据长度错误："
                f"期望={input_chunk_length}，"
                f"实际={len(latest_values)}"
            )

        latest_ts = TimeSeries.from_times_and_values(
            times=pd.date_range(
                start="2020-01-01",
                periods=input_chunk_length,
                freq="h"
            ),
            values=latest_values,
            columns=input_features
        )

        # 使用训练集Scaler进行转换
        latest_scaled = scaler.transform(
            latest_ts
        )

        # ============================================================
        # 15. 多步预测
        #
        # 例如：
        #
        # input_chunk_length  = 10
        # output_chunk_length = 1
        # horizon              = 5
        #
        # Darts内部自动：
        #
        # 10个历史点 → t+1
        #             ↓
        #          t+1加入窗口
        #             ↓
        #          → t+2
        #             ↓
        #          ...
        #             ↓
        #          → t+5
        #
        # 不需要自己写for循环。
        # ============================================================
        print("=" * 80)
        print("开始RNN预测")
        print("=" * 80)

        pred_scaled = eval_model.predict(
            n=horizon,
            series=latest_scaled,
            num_samples=1,
            batch_size=batch_size,
            verbose=False
        )

        # ============================================================
        # 16. 反归一化
        # ============================================================
        pred_inverse = scaler.inverse_transform(
            pred_scaled
        )

        predictions_original = (
            pred_inverse.values()
        )

        # ============================================================
        # 17. 提取目标变量
        # ============================================================
        target_indices = [
            input_features.index(target_column)
        ]

        predictions = (
            predictions_original[
                :,
                target_indices[0]
            ]
        )

        print(
            f"✅ RNN预测完成，"
            f"返回 {len(predictions)} 个预测值"
        )

        return (
            np.asarray(predictions)
            .flatten()
            .tolist()
        )

    except ImportError as e:

        print(
            f"[错误-RNN依赖缺失] "
            f"错误类型: {type(e).__name__}，"
            f"详细信息: {e}"
        )

        raise RuntimeError(
            f"RNN依赖缺失，请安装darts和"
            f"pytorch-lightning: {e}"
        ) from e

    except Exception as e:

        print(
            f"[错误-RNN预测失败] "
            f"错误类型: {type(e).__name__}，"
            f"详细信息: {e}"
        )

        raise RuntimeError(
            f"RNN模型预测失败: {e}"
        ) from e

def predict_tcn(df: pd.DataFrame, horizon: int) -> List[float]:
    """
    TCN模型训练与预测函数。

    处理流程：
        1. 将完整DataFrame转换为连续TimeSeries
        2. 划分训练集和验证集
        3. 使用训练集拟合Scaler
        4. 创建TCN模型
        5. 加载预训练最佳checkpoint
        6. 使用训练集 + 验证集进行二次训练
        7. EarlyStopping监控val_loss
        8. 加载二次训练后的最佳checkpoint
        9. 使用最新的input_chunk_length个历史点预测horizon步
        10. 反归一化并返回目标变量预测结果
    """

    try:
        import os
        import logging

        from darts import TimeSeries
        from darts.models import TCNModel
        from darts.dataprocessing.transformers import Scaler
        from pytorch_lightning.callbacks.early_stopping import EarlyStopping
        import torch

        os.environ["PL_LOGGING_LEVEL"] = "ERROR"

        for logger_name in [
            "pytorch_lightning",
            "pytorch_lightning.utilities.rank_zero",
            "pytorch_lightning.accelerators.cuda",
            "lightning",
            "lightning.pytorch",
            "lightning.pytorch.utilities.rank_zero",
            "lightning.pytorch.accelerators.cuda",
            "darts.models.forecasting.torch_forecasting_model",
            "darts.utils.data.torch_datasets.training_dataset",
        ]:
            logging.getLogger(logger_name).setLevel(logging.ERROR)

        input_features = Public_Config['input_columns']
        target_column = Public_Config['target_column']
        model_name = Model_Params_Config['tcn_model_name']
        work_dir = Model_Params_Config['work_dir']
        input_chunk_length = Model_Params_Config['input_chunk_length']
        output_chunk_length = Model_Params_Config['output_chunk_length']
        num_filters = Model_Params_Config['tcn_num_filters']
        kernel_size = Model_Params_Config['tcn_kernel_size']
        dilation_base = Model_Params_Config['tcn_dilation_base']
        num_layers = Model_Params_Config['tcn_num_layers']
        dropout = Model_Params_Config['tcn_dropout']
        batch_size = Model_Params_Config['batch_size']
        n_epochs = Model_Params_Config['n_epochs']
        lr = Model_Params_Config['lr']
        val_split = Model_Params_Config['val_split']
        patience = Model_Params_Config['patience']
        random_state = Public_Config['random_seed']

        if df is None or len(df) == 0:
            raise ValueError("输入DataFrame为空")

        if horizon <= 0:
            raise ValueError(f"horizon必须大于0，当前={horizon}")

        if not input_features:
            raise ValueError("input_columns为空")

        missing_features = [col for col in input_features if col not in df.columns]
        if missing_features:
            raise ValueError(f"DataFrame缺少输入特征列: {missing_features}")

        if target_column not in df.columns:
            raise ValueError(f"DataFrame缺少目标变量列: {target_column}")

        min_required_length = input_chunk_length + output_chunk_length
        if len(df) < min_required_length:
            raise ValueError(
                f"TCN数据不足。当前={len(df)}，至少需要={min_required_length}"
            )

        if not 0 < val_split < 1:
            raise ValueError(f"val_split必须在(0,1)之间，当前={val_split}")

        model_df = df[input_features].copy()
        values = np.asarray(model_df.values, dtype=np.float64)
        times = pd.date_range(start="2020-01-01", periods=len(values), freq="h")
        full_series = TimeSeries.from_times_and_values(
            times=times, values=values, columns=input_features
        )

        split_idx = int(len(full_series) * (1 - val_split))
        train_series = full_series[:split_idx]
        val_series = full_series[split_idx:]

        scaler = Scaler()
        train_scaled = scaler.fit_transform(train_series)
        val_scaled = scaler.transform(val_series)

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=patience,
            min_delta=1e-4,
            mode="min",
            verbose=False,
        )

        eval_model = TCNModel(
            input_chunk_length=input_chunk_length,
            output_chunk_length=output_chunk_length,
            num_filters=num_filters,
            kernel_size=kernel_size,
            dilation_base=dilation_base,
            weight_norm=False,
            num_layers=num_layers,
            dropout=dropout,
            batch_size=batch_size,
            n_epochs=n_epochs,
            optimizer_kwargs={"lr": lr},
            loss_fn=torch.nn.MSELoss(),
            random_state=random_state,
            save_checkpoints=True,
            model_name=f"{model_name}_retrain",
            work_dir=work_dir,
            force_reset=True,
            pl_trainer_kwargs={
                "callbacks": [early_stopping],
                "enable_progress_bar": True,
                "enable_model_summary": False,
                "logger": False,
            },
        )

        try:
            eval_model.load_weights_from_checkpoint(
                model_name=model_name, work_dir=work_dir, best=True
            )
            print(f"✅ TCN预训练权重加载成功: {model_name}")
        except Exception as e:
            raise RuntimeError(f"⚠️ 加载预训练权重失败: {e}") from e

        eval_model.fit(
            series=train_scaled,
            val_series=val_scaled,
            verbose=False,
            epochs=n_epochs,
        )
        print("✅ TCN二次训练完成")

        try:
            eval_model.load_weights_from_checkpoint(
                model_name=f"{model_name}_retrain", work_dir=work_dir, best=True
            )
            print("✅ 已加载验证损失最小的模型权重")
        except Exception as e:
            raise RuntimeError(f"⚠️ 加载最佳检查点失败: {e}") from e

        latest_values = np.asarray(
            df[input_features].iloc[-input_chunk_length:].values,
            dtype=np.float64
        )
        latest_ts = TimeSeries.from_times_and_values(
            times=pd.date_range(
                start="2020-01-01", periods=input_chunk_length, freq="h"
            ),
            values=latest_values,
            columns=input_features
        )
        latest_scaled = scaler.transform(latest_ts)


        pred_scaled = eval_model.predict(
            n=horizon,
            series=latest_scaled,
            num_samples=1,
            batch_size=batch_size,
            verbose=False
        )

        pred_inverse = scaler.inverse_transform(pred_scaled)
        predictions_original = pred_inverse.values()
        target_indices = [input_features.index(target_column)]
        predictions = predictions_original[:, target_indices[0]]

        print(f"✅ TCN预测完成，返回 {len(predictions)} 个预测值")
        return np.asarray(predictions).flatten().tolist()

    except ImportError as e:
        print(f"[错误-TCN依赖缺失] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"TCN依赖缺失，请安装darts和pytorch-lightning: {e}") from e
    except Exception as e:
        print(f"[错误-TCN预测失败] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"TCN模型预测失败: {e}") from e

def predict_tft(df: pd.DataFrame, horizon: int) -> List[float]:
    """
    TFT模型训练与预测函数。

    处理流程：
        1. 将完整DataFrame转换为连续TimeSeries
        2. 划分训练集和验证集
        3. 使用训练集拟合Scaler
        4. 创建TFT模型
        5. 加载预训练最佳checkpoint
        6. 使用训练集 + 验证集进行二次训练
        7. EarlyStopping监控val_loss
        8. 加载二次训练后的最佳checkpoint
        9. 使用最新的input_chunk_length个历史点预测horizon步
        10. 反归一化并返回目标变量预测结果
    """

    try:
        import os
        import logging

        from darts import TimeSeries
        from darts.models import TFTModel
        from darts.dataprocessing.transformers import Scaler
        from pytorch_lightning.callbacks.early_stopping import EarlyStopping
        import torch

        os.environ["PL_LOGGING_LEVEL"] = "ERROR"

        for logger_name in [
            "pytorch_lightning",
            "pytorch_lightning.utilities.rank_zero",
            "pytorch_lightning.accelerators.cuda",
            "lightning",
            "lightning.pytorch",
            "lightning.pytorch.utilities.rank_zero",
            "lightning.pytorch.accelerators.cuda",
            "darts.models.forecasting.torch_forecasting_model",
            "darts.utils.data.torch_datasets.training_dataset",
        ]:
            logging.getLogger(logger_name).setLevel(logging.ERROR)

        input_features = Public_Config['input_columns']
        target_column = Public_Config['target_column']
        model_name = Model_Params_Config['tft_model_name']
        work_dir = Model_Params_Config['work_dir']
        input_chunk_length = Model_Params_Config['input_chunk_length']
        output_chunk_length = Model_Params_Config['output_chunk_length']
        hidden_size = Model_Params_Config['tft_hidden_size']
        lstm_layers = Model_Params_Config['tft_lstm_layers']
        num_attention_heads = Model_Params_Config['tft_num_attention_heads']
        dropout = Model_Params_Config['tft_dropout']
        batch_size = Model_Params_Config['batch_size']
        n_epochs = Model_Params_Config['n_epochs']
        lr = Model_Params_Config['lr']
        val_split = Model_Params_Config['val_split']
        patience = Model_Params_Config['patience']
        random_state = Public_Config['random_seed']

        if df is None or len(df) == 0:
            raise ValueError("输入DataFrame为空")

        if horizon <= 0:
            raise ValueError(f"horizon必须大于0，当前={horizon}")

        if not input_features:
            raise ValueError("input_columns为空")

        missing_features = [col for col in input_features if col not in df.columns]
        if missing_features:
            raise ValueError(f"DataFrame缺少输入特征列: {missing_features}")

        if target_column not in df.columns:
            raise ValueError(f"DataFrame缺少目标变量列: {target_column}")

        min_required_length = input_chunk_length + output_chunk_length
        if len(df) < min_required_length:
            raise ValueError(
                f"TFT数据不足。当前={len(df)}，至少需要={min_required_length}"
            )

        if not 0 < val_split < 1:
            raise ValueError(f"val_split必须在(0,1)之间，当前={val_split}")

        model_df = df[input_features].copy()
        values = np.asarray(model_df.values, dtype=np.float64)
        times = pd.date_range(start="2020-01-01", periods=len(values), freq="h")
        full_series = TimeSeries.from_times_and_values(
            times=times, values=values, columns=input_features
        )

        split_idx = int(len(full_series) * (1 - val_split))
        train_series = full_series[:split_idx]
        val_series = full_series[split_idx:]

        scaler = Scaler()
        train_scaled = scaler.fit_transform(train_series)
        val_scaled = scaler.transform(val_series)

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=patience,
            min_delta=1e-4,
            mode="min",
            verbose=False,
        )

        eval_model = TFTModel(
            input_chunk_length=input_chunk_length,
            output_chunk_length=output_chunk_length,
            hidden_size=hidden_size,
            lstm_layers=lstm_layers,
            num_attention_heads=num_attention_heads,
            dropout=dropout,
            batch_size=batch_size,
            n_epochs=n_epochs,
            optimizer_kwargs={"lr": lr},
            random_state=random_state,
            save_checkpoints=True,
            model_name=f"{model_name}_retrain",
            work_dir=work_dir,
            force_reset=True,
            add_encoders=Model_Params_Config['tft_add_encoders'],
            pl_trainer_kwargs={
                "callbacks": [early_stopping],
                "enable_progress_bar": True,
                "enable_model_summary": False,
                "logger": False,
            },
            likelihood=None,
            loss_fn=torch.nn.MSELoss(),
        )

        try:
            eval_model.load_weights_from_checkpoint(
                model_name=model_name, work_dir=work_dir, best=True
            )
            print(f"✅ TFT预训练权重加载成功: {model_name}")
        except Exception as e:
            raise RuntimeError(f"⚠️ 加载预训练权重失败: {e}") from e

        eval_model.fit(
            series=train_scaled,
            val_series=val_scaled,
            verbose=False,
            epochs=n_epochs,
        )
        print("✅ TFT二次训练完成")

        try:
            eval_model.load_weights_from_checkpoint(
                model_name=f"{model_name}_retrain", work_dir=work_dir, best=True
            )
            print("✅ 已加载验证损失最小的模型权重")
        except Exception as e:
            raise RuntimeError(f"⚠️ 加载最佳检查点失败: {e}") from e

        latest_values = np.asarray(
            df[input_features].iloc[-input_chunk_length:].values,
            dtype=np.float64
        )
        latest_ts = TimeSeries.from_times_and_values(
            times=pd.date_range(
                start="2020-01-01", periods=input_chunk_length, freq="h"
            ),
            values=latest_values,
            columns=input_features
        )
        latest_scaled = scaler.transform(latest_ts)


        pred_scaled = eval_model.predict(
            n=horizon,
            series=latest_scaled,
            num_samples=1,
            batch_size=batch_size,
            verbose=False
        )

        pred_inverse = scaler.inverse_transform(pred_scaled)
        predictions_original = pred_inverse.values()
        target_indices = [input_features.index(target_column)]
        predictions = predictions_original[:, target_indices[0]]

        print(f"✅ TFT预测完成，返回 {len(predictions)} 个预测值")
        return np.asarray(predictions).flatten().tolist()

    except ImportError as e:
        print(f"[错误-TFT依赖缺失] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"TFT依赖缺失，请安装darts和pytorch-lightning: {e}") from e
    except Exception as e:
        print(f"[错误-TFT预测失败] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"TFT模型预测失败: {e}") from e


def predict_tsmixer(df: pd.DataFrame, horizon: int) -> List[float]:
    """
    TSMixer模型训练与预测函数。

    处理流程：
        1. 将完整DataFrame转换为连续TimeSeries
        2. 划分训练集和验证集
        3. 使用训练集拟合Scaler
        4. 创建TSMixer模型
        5. 加载预训练最佳checkpoint
        6. 使用训练集 + 验证集进行二次训练
        7. EarlyStopping监控val_loss
        8. 加载二次训练后的最佳checkpoint
        9. 使用最新的input_chunk_length个历史点预测horizon步
        10. 反归一化并返回目标变量预测结果
    """

    try:
        import os
        import logging

        from darts import TimeSeries
        from darts.models import TSMixerModel
        from darts.dataprocessing.transformers import Scaler
        from pytorch_lightning.callbacks.early_stopping import EarlyStopping
        import torch

        os.environ["PL_LOGGING_LEVEL"] = "ERROR"

        for logger_name in [
            "pytorch_lightning",
            "pytorch_lightning.utilities.rank_zero",
            "pytorch_lightning.accelerators.cuda",
            "lightning",
            "lightning.pytorch",
            "lightning.pytorch.utilities.rank_zero",
            "lightning.pytorch.accelerators.cuda",
            "darts.models.forecasting.torch_forecasting_model",
            "darts.utils.data.torch_datasets.training_dataset",
        ]:
            logging.getLogger(logger_name).setLevel(logging.ERROR)

        input_features = Public_Config['input_columns']
        target_column = Public_Config['target_column']
        model_name = Model_Params_Config['tsmixer_model_name']
        work_dir = Model_Params_Config['work_dir']
        input_chunk_length = Model_Params_Config['input_chunk_length']
        output_chunk_length = Model_Params_Config['output_chunk_length']
        hidden_size = Model_Params_Config['tsmixer_hidden_size']
        num_blocks = Model_Params_Config['tsmixer_num_blocks']
        dropout = Model_Params_Config['tsmixer_dropout']
        batch_size = Model_Params_Config['batch_size']
        n_epochs = Model_Params_Config['n_epochs']
        lr = Model_Params_Config['lr']
        val_split = Model_Params_Config['val_split']
        patience = Model_Params_Config['patience']
        random_state = Public_Config['random_seed']

        if df is None or len(df) == 0:
            raise ValueError("输入DataFrame为空")

        if horizon <= 0:
            raise ValueError(f"horizon必须大于0，当前={horizon}")

        if not input_features:
            raise ValueError("input_columns为空")

        missing_features = [col for col in input_features if col not in df.columns]
        if missing_features:
            raise ValueError(f"DataFrame缺少输入特征列: {missing_features}")

        if target_column not in df.columns:
            raise ValueError(f"DataFrame缺少目标变量列: {target_column}")

        min_required_length = input_chunk_length + output_chunk_length
        if len(df) < min_required_length:
            raise ValueError(
                f"TSMixer数据不足。当前={len(df)}，至少需要={min_required_length}"
            )

        if not 0 < val_split < 1:
            raise ValueError(f"val_split必须在(0,1)之间，当前={val_split}")

        model_df = df[input_features].copy()
        values = np.asarray(model_df.values, dtype=np.float64)
        times = pd.date_range(start="2020-01-01", periods=len(values), freq="h")
        full_series = TimeSeries.from_times_and_values(
            times=times, values=values, columns=input_features
        )

        split_idx = int(len(full_series) * (1 - val_split))
        train_series = full_series[:split_idx]
        val_series = full_series[split_idx:]

        scaler = Scaler()
        train_scaled = scaler.fit_transform(train_series)
        val_scaled = scaler.transform(val_series)

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=patience,
            min_delta=1e-4,
            mode="min",
            verbose=False,
        )

        eval_model = TSMixerModel(
            input_chunk_length=input_chunk_length,
            output_chunk_length=output_chunk_length,
            hidden_size=hidden_size,
            num_blocks=num_blocks,
            dropout=dropout,
            batch_size=batch_size,
            n_epochs=n_epochs,
            optimizer_kwargs={"lr": lr},
            loss_fn=torch.nn.MSELoss(),
            random_state=random_state,
            save_checkpoints=True,
            model_name=f"{model_name}_retrain",
            work_dir=work_dir,
            force_reset=True,
            pl_trainer_kwargs={
                "callbacks": [early_stopping],
                "enable_progress_bar": True,
                "enable_model_summary": False,
                "logger": False,
            },
        )

        try:
            eval_model.load_weights_from_checkpoint(
                model_name=model_name, work_dir=work_dir, best=True
            )
            print(f"✅ TSMixer预训练权重加载成功: {model_name}")
        except Exception as e:
            raise RuntimeError(f"⚠️ 加载预训练权重失败: {e}") from e

        eval_model.fit(
            series=train_scaled,
            val_series=val_scaled,
            verbose=False,
            epochs=n_epochs,
        )
        print("✅ TSMixer二次训练完成")

        try:
            eval_model.load_weights_from_checkpoint(
                model_name=f"{model_name}_retrain", work_dir=work_dir, best=True
            )
            print("✅ 已加载验证损失最小的模型权重")
        except Exception as e:
            raise RuntimeError(f"⚠️ 加载最佳检查点失败: {e}") from e

        latest_values = np.asarray(
            df[input_features].iloc[-input_chunk_length:].values,
            dtype=np.float64
        )
        latest_ts = TimeSeries.from_times_and_values(
            times=pd.date_range(
                start="2020-01-01", periods=input_chunk_length, freq="h"
            ),
            values=latest_values,
            columns=input_features
        )
        latest_scaled = scaler.transform(latest_ts)

        pred_scaled = eval_model.predict(
            n=horizon,
            series=latest_scaled,
            num_samples=1,
            batch_size=batch_size,
            verbose=False
        )

        pred_inverse = scaler.inverse_transform(pred_scaled)
        predictions_original = pred_inverse.values()
        target_indices = [input_features.index(target_column)]
        predictions = predictions_original[:, target_indices[0]]

        print(f"✅ TSMixer预测完成，返回 {len(predictions)} 个预测值")
        return np.asarray(predictions).flatten().tolist()

    except ImportError as e:
        print(f"[错误-TSMixer依赖缺失] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"TSMixer依赖缺失，请安装darts和pytorch-lightning: {e}") from e
    except Exception as e:
        print(f"[错误-TSMixer预测失败] 错误类型: {type(e).__name__}，详细信息: {e}")
        raise RuntimeError(f"TSMixer模型预测失败: {e}") from e

# ==================== 模型映射 ====================
MODEL_FUNCTIONS = {
    # 统计模型：
    'VAR': predict_var,
    'VECM': predict_vecm,
    'DFM': predict_dfm,
    # 机器学习模型：（带 Optuna 超参搜索）
    'RandomForest': predict_random_forest,
    'KNN': predict_knn,
    'PLSR': predict_plsr,
    #深度学习模型
    'Dlinear': predict_dlinear,
    'RNN': predict_rnn,
    'TCN': predict_tcn,
    'TFT': predict_tft,
    'TSMixer': predict_tsmixer,
}


def get_model_function(model_name: str):
    """根据模型名称获取对应的预测函数"""
    func = MODEL_FUNCTIONS.get(model_name)
    if func is None:
        raise ValueError(f"未知模型名称: {model_name}，可用模型: {list(MODEL_FUNCTIONS.keys())}")
    return func