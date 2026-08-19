"""
时间序列预测Agent系统 - 默认配置文件
单一数据源：所有变量定义从此处导出，其他脚本必须从这里导入
"""

from pathlib import Path
from typing import Dict, Any
from langchain_openai import ChatOpenAI
# ==================== 项目根路径（自动检测） ====================
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # MD_RAG_TS_Sci/
_DATA_DIR = _PROJECT_ROOT / "dataset"
_CACHE_DIR = _PROJECT_ROOT / "data_cache"

Public_Config = {
    "MAX_ROUNDS":3,
    "data_path": str(_DATA_DIR / "ETTh1.csv"),  # 数据文件路径（自动检测项目根目录）
    "input_columns": ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT'],
    
    "target_column": 'OT',

    "input_length": 512,       # 输入序列长度
    "horizon": 96,             # 预测步长
    "random_seed": 42,         # 随机种子

    "image_dir": "images",     # 分析图表输出目录

    "dataset_description": """## 数据集背景
 - 数据集：ETTh（电力变压器温度，Electricity Transformer Temperature）
 - 采样频率：每一个小时一个数据点（1-hour）
 - 变量：HUFL（负载率）、HULL（负载率）、MUFL（温度）、MULL（温度）、LUFL（温度）、LULL（温度）、OT（油温）""",

    "task_description": """## 预测任务描述
 - 预测任务：多变量单任务预测
 - 输入变量：HUFL（负载率）、HULL（负载率）、MUFL（温度）、MULL（温度）、LUFL（温度）、LULL（温度）、OT（油温）
 - 预测目标：OT（油温），单位：摄氏度
 - 历史窗口：512步，预测未来96步
 - 模型预测方法说明：每个基础预测模型都基于历史多变量预测未来多变量，再从预测的多变量中选择目标变量所在列作为预测结果，从而实现多变量预测单变量预测。""",

}

Rag_Config={
    "save_dir": str(_CACHE_DIR / "rag_cache"),  # RAG库缓存目录（自动检测项目根目录）
    "embedding_dim": 512,  # 嵌入维度
    "n_epochs": 2,  # 训练轮数
    "top_k": 3,  # 检索结果数量
    "domains": ['time', 'freq', 'tf'],  # 启用域
    "rag_data_path": str(_DATA_DIR / "ETTh2.csv"),  # RAG数据文件路径（自动检测项目根目录）
}

PreprocessAgent_Config = {
    "outlier_threshold": 1.5,       # IQR 异常值检测阈值
}

DataAnalysisAgent_Config = {
    
   }    

ModelEvalAgent_Config = {
    #可选模型列表、可选模型数量、最终选择模型数量、交叉验证折数
    "available_models": [
        "VAR", #向量自回归模型
        "VECM",#向量误差修正模型
        "RandomForest", #随机森林模型
        "KNN", #K-Nearest Neighbors，K近邻模型
        "PLSR", #Partial Least Squares Regression，偏最小二乘回归
        "Dlinear", #时间序列线性网络
        "RNN", #循环神经网络(GRU)
        "TCN", #时间卷积网络
        "TFT", #时序融合Transformer模型
        "TSMixer" #时间序列混合模型
    ],
    "k_final": 3,
    "n_candidates": 5,
    }


# ==================== 模型库参数配置 ====================
# 所有模型超参数统一从此配置块读取，失败后的默认参数
Model_Params_Config = {
    # --- VAR 模型参数 ---
    "var_maxlags": 10,           # 最大滞后阶数
    "var_criterion": "aic",     # 选阶准则
    "var_selected_order": 2,    # 选阶结果（自动选阶失败时的兜底值）
    #VECM 模型参数 ---
   "vecm_signif": 0.05,        # 协整检验显著性水平
   "vecm_maxlags": 20,         # 最大滞后阶数
   "vecm_deterministic_list": ["ci", "co", "n"],  # 确定性项列表
   "vecm_criterion_list": ["aic", "bic", "hqic"],  # 选阶准则列表
   # 优化超参数搜索
   "n_trials":20,  
   "cv_splits": 3,
   #深度学习模型公共参数
   "train_ratio":0.8,
   "patience": 5,
   "input_chunk_length": 10,
   "output_chunk_length": 1,
   "batch_size":32,
   "n_epochs":50,
   "lr":1e-3,
   "work_dir": str(_PROJECT_ROOT / "time_series_agent" / "utils" / "DL_model" / "checkpoints"),
    "train_data_path": str(_PROJECT_ROOT / "time_series_agent" / "utils" / "DL_model" / "ETTh2.csv"),
   "val_split":0.2,
   # --- Dlinear 模型参数 ---
   "dlinear_kernel_size":5,
   "dlinear_model_name": "ETTh2_Dlinear_Model",
   # --- RNN 模型参数 ---
   "rnn_hidden_dim": 32,
   "n_rnn_layers": 3,
   "rnn_dropout": 0.1,
   "rnn_model_name": "ETTh2_RNN_Model",
   # --- TCN 模型参数 ---
   "tcn_num_filters": 32,
   "tcn_kernel_size": 5,
   "tcn_model_name": "ETTh2_TCN_Model",
   "tcn_dilation_base": 2,
   "tcn_num_layers": 3,
   "tcn_dropout": 0.1,
   # --- TFT 模型参数 ---
   "tft_hidden_size": 32,
   "tft_num_rnn_layers": 3,
   "tft_dropout": 0.1,
   "tft_model_name": "ETTh2_TFT_Model",
   "tft_lstm_layers": 1,
   "tft_num_attention_heads": 4,
   "tft_add_encoders": {"cyclic": {"future": ["hour", "dayofweek", "month"]}},
   "tft_dropout": 0.1,
   # --- TSMixer 模型参数 ---
   "tsmixer_hidden_size": 64,
   "tsmixer_num_blocks": 3,
   "tsmixer_dropout": 0.1,
   "tsmixer_model_name": "ETTh2_TSMixer_Model",
}

WeightAllocAgent_Config = {
    "prediction_length": 96,            # 预测步长
}

ResultEvalAgent_Config = {
    "prediction_length": 96,            # 预测步长
}

ReflectionAgent_Config = {
    "prediction_length": 96,            # 预测步长
}

# LLM配置 - 单一扁平结构，作为模块唯一默认源
LLM_Config = {
    "provider": "openai",
    "model": "Qwen/Qwen3.5-35B-A3B",  # 使用的模型名称
    "temperature": 0.1,  # 温度参数，控制输出随机性
    "max_tokens": 4000,  # 最大输出token数
    "api_base": "https://api.siliconflow.cn/v1",  # API基础地址
    "api_key": "sk-opnidtrqafluhcbtklzzzzqkxbocejstqsaxajvfvzzedtbu"
}


def get_llm_instance() -> ChatOpenAI:
    """
    全局统一的 LLM 实例创建方法。
    所有需要创建 LLM 的调用方一律调用本方法（不传参），
    参数完全由模块级 LLM_CONFIG 决定，不需要额外考虑配置。

    Returns:
        ChatOpenAI: 可直接用于 .invoke / 绑定 Agent 的 LLM 实例
    """
    llm_params_dict: dict[str, Any] = {
        "model": LLM_Config["model"],
        "temperature": LLM_Config["temperature"],
        "max_tokens": LLM_Config["max_tokens"],
        "base_url": LLM_Config["api_base"],
        "api_key": LLM_Config["api_key"],
        "extra_body": {
            "enable_thinking": False
        },
        "timeout": 60,  # 60秒超时
        "max_retries": 5
    }

    llm_params_dict = {k: v for k, v in llm_params_dict.items() if v is not None}
    return ChatOpenAI(**llm_params_dict)
