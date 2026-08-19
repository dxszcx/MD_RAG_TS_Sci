"""
时间序列预测Agent系统 - 多域RAG构建模块
功能：
1. 加载RAG数据，步长1划分样本
2. 生成三个域的历史窗口样本集：时域（原始）、频域（FFT幅度谱）、时频域（STFT时频谱）
3. 为每个域分别训练TS2Vec模型并保存权重
4. 编码每个域的历史窗口为向量，构建向量库
5. 提供多域检索：分别从三个库检索，合并去重排序返回Top-K
"""

import os
import numpy as np
import pandas as pd
import pickle
import sys
from typing import List, Tuple, Dict, Any, Optional
from scipy.signal import stft
import tempfile
ts2vec_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'ts2vec')
if ts2vec_path not in sys.path:
    sys.path.insert(0, ts2vec_path)

import torch
from ts2vec import TS2Vec


class RAGBuilder:
    """
    多域RAG构建器
    支持时域、频域、时频域三个独立域的训练和检索
    """

    def __init__(self, save_dir: str, embedding_dim: int,
                 history_len: int, future_len: int,
                 device: str, input_columns: List[str],
                 rag_file_path: str, n_epochs: int,
                 domains: List[str]):
        """
        初始化多域RAG构建器

        Args:
            save_dir: 保存目录
            embedding_dim: 嵌入维度（所有域统一）
            history_len: 历史序列长度（时域长度）
            future_len: 未来序列长度
            device: 设备
            input_columns: 输入列名列表
            rag_file_path: RAG数据文件路径
            n_epochs: TS2Vec训练轮数
            domains: 要使用的域列表，默认 ['time', 'freq', 'tf']
        """
        from time_series_agent.config.configs import Public_Config

        self.history_len = history_len
        self.future_len = future_len
        self.input_columns = Public_Config["input_columns"]
        self.target_column = Public_Config["target_column"]
        self.num_input_dims = len(self.input_columns)
        self.embedding_dim = embedding_dim
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.domains = domains if domains else ['time', 'freq', 'tf']  # 默认三个域

        # 创建保存目录
        rag_subdir = f"history_{history_len}_pred_{future_len}_rag_{embedding_dim}"
        self.save_dir = os.path.join(save_dir, rag_subdir)
        os.makedirs(self.save_dir, exist_ok=True)

        # 存储三个域的模型和向量
        self.ts2vec_models = {domain: None for domain in self.domains}
        self.vectors_dict = {domain: None for domain in self.domains}
        # futures 所有域共用（索引一致）
        self.futures = None

        # 频域和时频域的参数
        self.n_freq = history_len // 2 + 1  # 频域序列长度（rfft）
        # STFT参数：窗口长度128，步长64（可调）
        self.stft_window = 128
        self.stft_step = self.stft_window // 2
        # 时频域时间点数
        self.n_tf_time = (history_len - self.stft_window) // self.stft_step + 1
        self.n_tf_freq = self.stft_window // 2 + 1

        # 初始化时自动构建/加载RAG库
        if rag_file_path:
            print("=" * 60)
            print("多域RAG构建器初始化：自动构建/加载RAG库")
            print(f"启用域: {self.domains}")
            print("=" * 60)
            self.build_or_load(
                rag_file_path=rag_file_path,
                history_len=history_len,
                future_len=future_len,
                n_epochs=n_epochs,
            )
            print("多域RAG库准备完毕，可直接使用 multi_domain_search() 方法")
            print("=" * 60)

    # -------------------- 数据加载与样本生成 --------------------
    def load_rag_data(self, rag_file_path: str) -> pd.DataFrame:
        from time_series_agent.utils.sample_generator import load_and_convert
        df = load_and_convert(rag_file_path, "date",value_columns=self.input_columns)
        return df

    def create_rag_samples(self, df: pd.DataFrame, history_len: int,
                           future_len: int, step: int) -> dict[str, Any]:
        """
        创建多域RAG样本集（时域、频域、时频域）

        时域：原始序列 (n, history_len, num_dims)
        频域：FFT幅度谱 (n, n_freq, num_dims)
        时频域：STFT时频谱 (n, n_tf_time, n_tf_freq * num_dims)

        使用缓存：如果 multi_domain_rag_samples.pkl 存在则直接加载
        """
        from time_series_agent.utils.sample_generator import build_samples

        # ★★★ 1. 检查多域样本集缓存 ★★★
        multi_domain_file = os.path.join(self.save_dir, "multi_domain_rag_samples.pkl")

        if os.path.exists(multi_domain_file):
            print(f"从缓存加载多域RAG样本集: {multi_domain_file}")
            with open(multi_domain_file, 'rb') as f:
                samples = pickle.load(f)
            print(f"  时域样本: {samples['time']['X'].shape}")
            print(f"  频域样本: {samples['freq']['X'].shape}")
            print(f"  时频域样本: {samples['tf']['X'].shape}")
            return samples

        print("多域RAG样本集缓存不存在，开始生成...")

        # ★★★ 2. 生成时域样本（不保存到磁盘） ★★★
        print("  生成时域样本...")
        with tempfile.TemporaryDirectory() as tmpdir:
            X_time, Y = build_samples(
                df=df,
                history_len=history_len,
                future_len=future_len,
                input_features=self.input_columns,
                target=self.target_column,
                save_dir = tmpdir,  # ← 不保存，避免重复
                step=step,
            )
        n_samples = X_time.shape[0]
        print(f"    时域样本形状: {X_time.shape}")
        print(f"    未来序列形状: {Y.shape}")

        # ★★★ 3. 生成频域样本（FFT幅度谱） ★★★
        print("  生成频域样本（FFT幅度谱）...")
        X_freq = np.zeros((n_samples, self.n_freq, self.num_input_dims), dtype=np.float32)
        for i in range(n_samples):
            # 对每个样本的每个变量做 rfft，取幅度
            fft_vals = np.fft.rfft(X_time[i], axis=0)  # (n_freq, num_dims)
            X_freq[i] = np.abs(fft_vals)  # 取模（幅度谱）
        print(f"    频域样本形状: {X_freq.shape}")

        # ★★★ 先处理第一个样本，确定时频域维度 ★★★
        print("  计算时频域维度...")
        sample_first = X_time[0]
        tf_features_first = []
        for d in range(self.num_input_dims):
            f, t, Zxx = stft(
                sample_first[:, d],
                fs=1.0,
                window='hann',
                nperseg=self.stft_window,
                noverlap=self.stft_window - self.stft_step
            )
            magnitude = np.abs(Zxx).T
            tf_features_first.append(magnitude)

        actual_tf_time = tf_features_first[0].shape[0]
        actual_tf_freq = tf_features_first[0].shape[1]
        print(f"    STFT参数: 窗口={self.stft_window}, 步长={self.stft_step}")
        print(f"    实际时间窗数={actual_tf_time}, 频率点数={actual_tf_freq}")

        # 更新类属性
        self.n_tf_time = actual_tf_time
        self.n_tf_freq = actual_tf_freq

        # ★★★ 生成时频域样本 ★★★
        print("  生成时频域样本（STFT时频谱）...")
        X_tf = np.zeros(
            (n_samples, actual_tf_time, actual_tf_freq * self.num_input_dims),
            dtype=np.float32
        )

        for i in range(n_samples):
            tf_features = []
            for d in range(self.num_input_dims):
                f, t, Zxx = stft(
                    X_time[i, :, d],
                    fs=1.0,
                    window='hann',
                    nperseg=self.stft_window,
                    noverlap=self.stft_window - self.stft_step
                )
                magnitude = np.abs(Zxx).T

                # ★★★ 确保形状统一 ★★★
                if magnitude.shape[0] != actual_tf_time:
                    if magnitude.shape[0] > actual_tf_time:
                        magnitude = magnitude[:actual_tf_time, :]
                    else:
                        pad = np.zeros((actual_tf_time - magnitude.shape[0], magnitude.shape[1]))
                        magnitude = np.vstack([magnitude, pad])

                if magnitude.shape[1] != actual_tf_freq:
                    if magnitude.shape[1] > actual_tf_freq:
                        magnitude = magnitude[:, :actual_tf_freq]
                    else:
                        pad = np.zeros((magnitude.shape[0], actual_tf_freq - magnitude.shape[1]))
                        magnitude = np.hstack([magnitude, pad])

                tf_features.append(magnitude)
            X_tf[i] = np.concatenate(tf_features, axis=1)

        print(f"    时频域样本形状: {X_tf.shape}")

        # ★★★ 5. 构建多域样本集 ★★★
        samples = {
            'time': {'X': X_time, 'Y': Y},
            'freq': {'X': X_freq, 'Y': Y},
            'tf': {'X': X_tf, 'Y': Y}
        }

        # ★★★ 6. 保存多域样本集到本地（只保存这一次） ★★★
        with open(multi_domain_file, 'wb') as f:
            pickle.dump(samples, f)
        print(f"多域RAG样本集已保存到: {multi_domain_file}")
        print(f"  文件大小: {os.path.getsize(multi_domain_file) / 1024 / 1024:.2f} MB")

        return samples

    def load_rag_samples(self) -> dict[str, Any]:
        """
        加载多域RAG样本集

        Returns:
            Dict: {'time': {'X': ndarray, 'Y': ndarray},
                   'freq': {'X': ndarray, 'Y': ndarray},
                   'tf': {'X': ndarray, 'Y': ndarray}}
        """
        multi_domain_file = os.path.join(self.save_dir, "multi_domain_rag_samples.pkl")

        if not os.path.exists(multi_domain_file):
            raise FileNotFoundError(
                f"多域RAG样本集文件不存在: {multi_domain_file}\n"
                f"请先调用 create_rag_samples() 生成样本集。"
            )

        with open(multi_domain_file, 'rb') as f:
            samples = pickle.load(f)

        print(f"多域RAG样本集加载完成: {multi_domain_file}")
        print(f"  样本数量: {len(samples['time']['X'])}")
        print(f"  时域样本: {samples['time']['X'].shape}")
        print(f"  频域样本: {samples['freq']['X'].shape}")
        print(f"  时频域样本: {samples['tf']['X'].shape}")

        return samples

    # -------------------- TS2Vec训练与编码 --------------------
    def train_ts2vec(self, samples: dict[str, Any], n_epochs: int):
        """为每个域训练TS2Vec模型"""
        for domain in self.domains:
            X_domain = samples[domain]['X']
            n_samples, seq_len, input_dims = X_domain.shape

            # 测试模式截断
            if n_samples > 100:
                X_domain = X_domain[:100]
                n_samples = X_domain.shape[0]
                print(f"⚠️ [测试模式] {domain}域仅使用前100条样本训练")

            print(f"开始训练 {domain}域 TS2Vec，样本数: {n_samples}, 序列长度: {seq_len}, 输入维度: {input_dims}")

            model = TS2Vec(
                input_dims=input_dims,
                output_dims=self.embedding_dim,
                device=self.device,
                batch_size=256,
                lr=0.0005
            )
            loss_log = model.fit(X_domain, n_epochs=n_epochs, verbose=True)

            # 保存模型
            model_path = os.path.join(self.save_dir, f"ts2vec_model_{domain}.pkl")
            model.save(model_path)
            self.ts2vec_models[domain] = model
            print(f"{domain}域TS2Vec训练完成，最终损失: {loss_log[-1]:.6f}，模型保存至 {model_path}")

    def load_ts2vec_model(self, domain: str) -> bool:
        model_path = os.path.join(self.save_dir, f"ts2vec_model_{domain}.pkl")
        if not os.path.exists(model_path):
            return False
        # 需要知道输入维度，从保存的样本中推断或存储元数据
        # 这里我们使用域对应的输入维度：
        if domain == 'time':
            input_dims = self.num_input_dims
        elif domain == 'freq':
            input_dims = self.num_input_dims
        else:  # tf
            input_dims = self.n_tf_freq * self.num_input_dims
        model = TS2Vec(
            input_dims=input_dims,
            output_dims=self.embedding_dim,
            device=self.device
        )
        model.load(model_path)
        self.ts2vec_models[domain] = model
        print(f"{domain}域TS2Vec模型加载完成 (input_dims={input_dims})")
        return True

    def encode_samples(self, samples: dict[str, Any]):
        """为每个域编码所有历史窗口为向量"""
        for domain in self.domains:
            model = self.ts2vec_models.get(domain)
            if model is None:
                raise ValueError(f"{domain}域TS2Vec模型未加载或训练")

            X_domain = samples[domain]['X']
            n_samples = X_domain.shape[0]

            # 测试模式截断
            if n_samples > 100:
                X_domain = X_domain[:100]
                n_samples = X_domain.shape[0]
                print(f"⚠️ [测试模式] {domain}域仅编码前100条样本")

            encoded = model.encode(
                X_domain,
                encoding_window='full_series',
                batch_size=256,
                domain_name=domain
            )
            # encoded: (n_samples, embedding_dim)
            vectors = np.array(encoded)
            # L2归一化
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            vectors = vectors / norms

            self.vectors_dict[domain] = vectors
            print(f"{domain}域编码完成，向量形状: {vectors.shape}")

        # 保存futures（所有域共用，从time域取）
        self.futures = [samples['time']['Y'][i].flatten() for i in range(len(samples['time']['Y']))]

        # 保存所有向量库和元数据
        rag_store = {
            'vectors_dict': self.vectors_dict,
            'futures': self.futures,
            'embedding_dim': self.embedding_dim,
            'domains': self.domains,
            'history_len': self.history_len,
            'future_len': self.future_len,
            'input_columns': self.input_columns,
            'target_column': self.target_column,
            'num_input_dims': self.num_input_dims,
            'n_freq': self.n_freq,
            'n_tf_time': self.n_tf_time,
            'n_tf_freq': self.n_tf_freq,
            'stft_window': self.stft_window,
            'stft_step': self.stft_step,
        }
        rag_store_file = os.path.join(self.save_dir, "multi_domain_rag_store.pkl")
        with open(rag_store_file, 'wb') as f:
            pickle.dump(rag_store, f)
        print(f"多域RAG存储编码完成，保存至 {rag_store_file}")

    def load_rag_store(self) -> bool:
        rag_store_file = os.path.join(self.save_dir, "multi_domain_rag_store.pkl")
        if not os.path.exists(rag_store_file):
            return False
        with open(rag_store_file, 'rb') as f:
            rag_store = pickle.load(f)
        self.vectors_dict = rag_store['vectors_dict']
        self.futures = rag_store['futures']
        self.embedding_dim = rag_store['embedding_dim']
        self.domains = rag_store['domains']
        self.n_freq = rag_store.get('n_freq', self.history_len // 2 + 1)
        self.n_tf_time = rag_store.get('n_tf_time', (self.history_len - 128) // 64 + 1)
        self.n_tf_freq = rag_store.get('n_tf_freq', 65)
        print(f"多域RAG存储加载完成，共 {len(self.futures)} 条样本，域: {self.domains}")
        return True

    # -------------------- 检索 --------------------
    def _transform_query(self, query_history: np.ndarray, domain: str) -> np.ndarray:
        """将查询历史序列转换为指定域表示"""
        if domain == 'time':
            # 确保形状 (history_len, num_dims)
            if query_history.ndim == 2:
                return query_history
            else:
                raise ValueError("时域查询需为2D (history_len, num_dims)")
        elif domain == 'freq':
            # 对每个变量做rfft取幅度
            if query_history.ndim != 2 or query_history.shape[1] != self.num_input_dims:
                raise ValueError("频域查询需为 (history_len, num_dims)")
            fft_vals = np.fft.rfft(query_history, axis=0)
            return np.abs(fft_vals)  # (n_freq, num_dims)
        elif domain == 'tf':
            # 对每个变量做STFT，拼接
            if query_history.ndim != 2:
                raise ValueError("时频域查询需为 (history_len, num_dims)")
            tf_features = []
            for d in range(self.num_input_dims):
                f, t, Zxx = stft(query_history[:, d], fs=1.0, window='hann',
                                 nperseg=self.stft_window, noverlap=self.stft_window - self.stft_step)
                magnitude = np.abs(Zxx).T  # (n_tf_time, n_tf_freq)
                tf_features.append(magnitude)
            return np.concatenate(tf_features, axis=1)  # (n_tf_time, n_tf_freq*num_dims)
        else:
            raise ValueError(f"未知域: {domain}")


    def multi_domain_search(self, query_history: np.ndarray, top_k: int,
                            domains: Optional[List[str]]) -> List[dict[str, Any]]:
        """
        多域检索：分别从指定域检索，合并去重排序

        Args:
            query_history: 查询历史序列 (history_len, num_dims)
            top_k: 最终返回的数量
            domains: 要检索的域列表，默认所有域

        Returns:
            List[Dict]: 每个条目包含:
                - similarity: 相似度（0-1）
                - sequence_values: RAG完整未来序列值（list）
        """
        if domains is None:
            domains = self.domains

        # 检查模型和向量库是否加载
        for d in domains:
            if self.ts2vec_models.get(d) is None:
                raise ValueError(f"{d}域TS2Vec模型未加载，请先构建或加载RAG库")
            if self.vectors_dict.get(d) is None:
                raise ValueError(f"{d}域向量库未加载")

        all_results = []  # 存储 (similarity, future_seq, domain, idx)

        for domain in domains:
            # 转换查询
            query_domain = self._transform_query(query_history, domain)
            # 调整形状为 (1, seq_len, input_dims)
            if domain == 'time' or domain == 'freq':
                # 已经是 (seq_len, input_dims)
                query_input = query_domain[np.newaxis, ...]  # (1, seq_len, input_dims)
            else:  # tf
                query_input = query_domain[np.newaxis, ...]  # (1, n_tf_time, n_tf_freq*num_dims)

            # 编码查询
            model = self.ts2vec_models[domain]
            query_vec = model.encode(query_input, encoding_window='full_series', batch_size=1)[0]
            query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-12)

            # 检索该域
            vectors = self.vectors_dict[domain]  # (n_samples, embedding_dim)
            distances = np.linalg.norm(vectors - query_vec, axis=1)
            similarities = 1.0 / (1.0 + distances)
            # 获取该域 top_k * 3 候选，因为后续去重可能减少
            top_candidates = min(len(similarities), max(top_k * 3, 10))
            sorted_idx = np.argsort(similarities)[::-1][:top_candidates]

            for idx in sorted_idx:
                sim = float(similarities[idx])
                future_seq = self.futures[idx]
                all_results.append((sim, future_seq, domain, idx))

        # 按相似度降序排序
        all_results.sort(key=lambda x: x[0], reverse=True)

        # 去重：如果两个结果对应相同的future序列（或相同索引），保留相似度高的
        seen_indices = set()
        unique_results = []
        for sim, future_seq, domain, idx in all_results:
            if idx not in seen_indices:
                seen_indices.add(idx)
                unique_results.append({
                    "similarity": round(float(sim), 6),
                    "sequence_values": future_seq.flatten().tolist(),
                })
                if len(unique_results) >= top_k:
                    break

        return unique_results[:top_k]

    # -------------------- 构建与加载 --------------------
    def build(self, rag_file_path: str, history_len: int,
              future_len: int, n_epochs: int) -> dict:
        print("=" * 60)
        print("多域RAG构建流程")
        print("=" * 60)

        print("\n1. 加载RAG数据...")
        df = self.load_rag_data(rag_file_path)

        print("\n2. 创建多域RAG样本集...")
        samples = self.create_rag_samples(df, history_len, future_len,step=1)

        print("\n3. 训练多域TS2Vec模型...")
        self.train_ts2vec(samples, n_epochs)

        print("\n4. 编码多域样本...")
        self.encode_samples(samples)

        return {
            "rag_file": rag_file_path,
            "num_samples": len(samples['time']['X']),
            "embedding_dim": self.embedding_dim,
            "num_input_dims": self.num_input_dims,
            "domains": self.domains,
        }

    def build_or_load(self, rag_file_path: str, history_len: int,
                      future_len: int, n_epochs: int) -> dict:
        rag_store_exists = os.path.exists(os.path.join(self.save_dir, "multi_domain_rag_store.pkl"))
        # 检查所有域的模型是否存在
        models_exist = all(os.path.exists(os.path.join(self.save_dir, f"ts2vec_model_{domain}.pkl"))
                           for domain in self.domains)
        samples_exists = os.path.exists(os.path.join(self.save_dir, "multi_domain_rag_samples.pkl"))

        if rag_store_exists and models_exist:
            print("检测到多域RAG库和所有模型权重均存在，直接加载...")
            model_loaded = all(self.load_ts2vec_model(domain) for domain in self.domains)
            rag_loaded = self.load_rag_store()
            if model_loaded and rag_loaded:
                return {
                    "rag_file": rag_file_path,
                    "num_samples": len(self.futures),
                    "embedding_dim": self.embedding_dim,
                    "num_input_dims": self.num_input_dims,
                    "domains": self.domains,
                    "loaded": True,
                }
            print("加载失败，将重新构建多域RAG库...")

        if models_exist:
            print("检测到模型权重存在但RAG库不存在，加载权重并构建RAG库...")
            for domain in self.domains:
                if not self.load_ts2vec_model(domain):
                    raise RuntimeError(f"{domain}域模型权重存在但加载失败")

            if samples_exists:
                print("加载已有样本集...")
                samples = self.load_rag_samples()
            else:
                print("创建新样本集...")
                df = self.load_rag_data(rag_file_path)
                samples = self.create_rag_samples(df, history_len, future_len)

            print("编码样本构建多域RAG库...")
            self.encode_samples(samples)

            return {
                "rag_file": rag_file_path,
                "num_samples": len(samples['time']['X']),
                "embedding_dim": self.embedding_dim,
                "num_input_dims": self.num_input_dims,
                "domains": self.domains,
                "loaded": True,
            }

        print("开始完整构建多域RAG流程（训练模型 + 编码构建RAG库）...")
        return self.build(rag_file_path, history_len, future_len, n_epochs)