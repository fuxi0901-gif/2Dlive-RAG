"""
Embedding 服务：统一封装向量化能力
特性：
    1. 本地模型缓存（避免重复下载）
    2. SSL 证书问题自动修复
    3. HuggingFace 镜像加速
    4. 降级模式（模型不可用时返回哈希向量）
    5. 批量编码（性能优化）
    6. 缓存编码结果（避免重复计算）
"""
import os
import ssl
import hashlib
import json
from typing import List, Optional, Dict, Any
from pathlib import Path

# 禁用 SSL 证书验证（解决国内镜像站证书问题）
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['PYTHONHTTPSVERIFY'] = '0'
os.environ['HF_HUB_DISABLE_SYMLINKS'] = '1'

# 设置 HuggingFace 镜像（如果未设置）
if not os.getenv('HF_ENDPOINT'):
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

try:
    import urllib3
    urllib3.disable_warnings()
except ImportError:
    pass

# 全局禁用 SSL 验证（针对 httpx/requests）
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except Exception:
    pass


class EmbeddingService:
    """统一的 Embedding 服务"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.model_name = model_name
        self._model = None  # SentenceTransformer 实例（方式1）
        self._tokenizer = None  # transformers tokenizer（方式2）
        self._torch_model = None  # transformers model（方式2）
        self._backend = None  # "sentence_transformers" 或 "transformers"
        self._available: Optional[bool] = None
        self._dimension: int = 512  # bge-small-zh 默认维度
        self._cache: Dict[str, List[float]] = {}  # 简单的内存缓存
        self._cache_dir = Path("./backend/knowledge_base/embedding_cache")
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _load_model(self) -> bool:
        """尝试加载 Embedding 模型（优先 SentenceTransformer，失败则用 transformers 直接加载）"""
        if self._available is not None:
            return self._available

        # 尝试禁用 SSL 验证
        try:
            import httpx
            original_init = httpx.Client.__init__

            def patched_init(self, *args, **kwargs):
                kwargs.setdefault('verify', False)
                return original_init(self, *args, **kwargs)

            httpx.Client.__init__ = patched_init
        except Exception:
            pass

        print(f"[Embedding] 正在加载模型: {self.model_name}")

        # 方式1：尝试 SentenceTransformer（新版 5.x 可能不兼容旧模型）
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device="cpu")
            test_vec = self._model.encode(["测试"])
            self._dimension = len(test_vec[0])
            self._available = True
            self._backend = "sentence_transformers"
            print(f"[Embedding] 模型加载成功 (SentenceTransformer), 维度: {self._dimension}")
            return True
        except Exception as e:
            print(f"[Embedding] SentenceTransformer 加载失败: {e}")
            print(f"[Embedding] 尝试用 transformers 直接加载...")

        # 方式2：用 transformers 直接加载 BGE 模型（兼容新版 transformers）
        try:
            import torch
            from transformers import AutoTokenizer, AutoModel

            # local_files_only=True：强制使用本地缓存，不联网检查（避免镜像超时）
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=True
            )
            self._torch_model = AutoModel.from_pretrained(
                self.model_name, local_files_only=True
            )
            self._torch_model.eval()
            self._device = "cpu"

            # 测试编码获取维度
            test_inputs = self._tokenizer(
                "测试", padding=True, truncation=True,
                return_tensors="pt", max_length=512,
            )
            with torch.no_grad():
                test_outputs = self._torch_model(**test_inputs)
                # BGE 模型用 [CLS] token (last_hidden_state[:, 0]) 作为句向量
                test_emb = test_outputs.last_hidden_state[:, 0]
                test_emb = torch.nn.functional.normalize(test_emb, p=2, dim=1)

            self._dimension = test_emb.shape[1]
            self._available = True
            self._backend = "transformers"
            print(f"[Embedding] 模型加载成功 (transformers), 维度: {self._dimension}")
            return True

        except Exception as e:
            print(f"[Embedding] transformers 加载也失败，启用降级模式: {e}")
            self._available = False
            self._model = None
            self._dimension = 256
            return False

    def is_available(self) -> bool:
        """是否可用（真模型），会触发懒加载"""
        if self._available is None:
            self._load_model()
        return self._available

    def is_loaded(self) -> bool:
        """模型是否已加载（不触发懒加载，用于启动时统计）"""
        return self._available is True

    @property
    def dimension(self) -> int:
        """向量维度"""
        return self._dimension

    def _encode_with_model(
        self, texts: List[str], batch_size: int = 32, show_progress: bool = False
    ) -> List[List[float]]:
        """使用已加载的模型编码文本（自动选择后端）"""
        if self._backend == "sentence_transformers" and self._model is not None:
            vectors = self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
            )
            return vectors.tolist()

        elif self._backend == "transformers" and self._torch_model is not None:
            import torch

            all_vectors = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                inputs = self._tokenizer(
                    batch, padding=True, truncation=True,
                    return_tensors="pt", max_length=512,
                )
                with torch.no_grad():
                    outputs = self._torch_model(**inputs)
                    # BGE 模型用 [CLS] token (last_hidden_state[:, 0]) 作为句向量
                    emb = outputs.last_hidden_state[:, 0]
                    # L2 归一化
                    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                all_vectors.extend(emb.tolist())

                if show_progress and len(texts) > batch_size:
                    done = min(i + batch_size, len(texts))
                    print(f"[Embedding] 编码进度: {done}/{len(texts)}")

            return all_vectors

        else:
            raise RuntimeError("没有可用的编码后端")

    def _hash_vector(self, text: str) -> List[float]:
        """
        降级模式：基于哈希生成伪向量
        不是真正的语义向量，但可以保证系统可用
        """
        # 使用 SHA256 哈希生成确定性向量
        hash_obj = hashlib.sha256(text.encode("utf-8"))
        hash_bytes = hash_obj.digest()

        # 重复哈希到目标维度
        vector = []
        for i in range(0, self._dimension):
            byte_val = hash_bytes[i % len(hash_bytes)]
            # 归一化到 [-1, 1]
            vector.append((byte_val - 128) / 128)

        # L2 归一化
        import math
        norm = math.sqrt(sum(x * x for x in vector)) or 1
        return [x / norm for x in vector]

    def _get_cache_key(self, text: str) -> str:
        """生成缓存键（包含模型名+维度，避免不同模型间缓存污染）"""
        # 关键修复：缓存键必须包含模型信息，否则切换模型后旧缓存会导致维度不一致
        model_info = f"{self.model_name}_d{self._dimension}"
        return hashlib.md5(f"{model_info}::{text}".encode("utf-8")).hexdigest()

    def _load_from_cache(self, cache_key: str) -> Optional[List[float]]:
        """从磁盘缓存加载"""
        cache_file = self._cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return None

    def _save_to_cache(self, cache_key: str, vector: List[float]):
        """保存到磁盘缓存"""
        cache_file = self._cache_dir / f"{cache_key}.json"
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(vector, f)
        except Exception:
            pass

    def encode(self, texts: List[str], batch_size: int = 32, show_progress: bool = False) -> List[List[float]]:
        """
        编码文本为向量
        Args:
            texts: 文本列表
            batch_size: 批量大小
            show_progress: 是否显示进度条
        """
        if not texts:
            return []

        results = []
        remaining_texts = []
        remaining_indices = []

        # 1. 检查内存缓存
        for i, text in enumerate(texts):
            cache_key = self._get_cache_key(text)
            if cache_key in self._cache:
                results.append((i, self._cache[cache_key]))
            else:
                remaining_texts.append(text)
                remaining_indices.append(i)

        # 2. 检查磁盘缓存
        disk_remaining_texts = []
        disk_remaining_indices = []
        for i, text in zip(remaining_indices, remaining_texts):
            cache_key = self._get_cache_key(text)
            disk_vec = self._load_from_cache(cache_key)
            if disk_vec is not None:
                results.append((i, disk_vec))
                self._cache[cache_key] = disk_vec
            else:
                disk_remaining_texts.append(text)
                disk_remaining_indices.append(i)

        # 3. 编码未缓存的文本
        new_vectors = []
        if disk_remaining_texts:
            if self.is_available():
                # 真模型编码
                try:
                    new_vectors = self._encode_with_model(
                        disk_remaining_texts, batch_size, show_progress
                    )
                except Exception as e:
                    print(f"[Embedding] 编码失败，使用降级模式: {e}")
                    new_vectors = [self._hash_vector(t) for t in disk_remaining_texts]
            else:
                # 降级模式
                new_vectors = [self._hash_vector(t) for t in disk_remaining_texts]

            # 缓存结果
            for text, vec in zip(disk_remaining_texts, new_vectors):
                cache_key = self._get_cache_key(text)
                self._cache[cache_key] = vec
                self._save_to_cache(cache_key, vec)

            for i, vec in zip(disk_remaining_indices, new_vectors):
                results.append((i, vec))

        # 4. 按原始顺序返回
        results.sort(key=lambda x: x[0])
        return [vec for _, vec in results]

    def encode_single(self, text: str) -> List[float]:
        """编码单个文本"""
        return self.encode([text])[0]


# 全局单例
_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    """获取 Embedding 服务单例"""
    global _embedding_service
    if _embedding_service is None:
        model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
        _embedding_service = EmbeddingService(model_name=model_name)
    return _embedding_service
