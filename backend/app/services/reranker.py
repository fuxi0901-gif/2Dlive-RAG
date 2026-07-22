"""
Cross-Encoder 重排服务（对标大厂 RAG 检索精排阶段）

使用 bge-reranker-base 对召回的候选切片进行精排：
    - 输入：query + 候选文档列表（来自向量检索 + BM25 召回）
    - 输出：按相关性分数重排序的文档列表

对标产品：
    - 阿里百炼：向量召回 + Cross-Encoder 精排
    - 腾讯云知识库：多路召回 + 重排模型
    - OpenAI：检索 + Rerank API

模型：
    - BAAI/bge-reranker-base（约 1.1GB，中文优化，免费开源）
    - 使用 HuggingFace 镜像加速下载

降级策略：
    - 模型不可用时，按原始分数排序（不影响系统可用性）
    - 支持后台异步加载（不阻塞启动和请求）
"""
import os
import ssl
import hashlib
import threading
from typing import List, Dict, Optional, Tuple

# SSL 修复（与 embeddings.py 保持一致）
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['PYTHONHTTPSVERIFY'] = '0'

if not os.getenv('HF_ENDPOINT'):
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

try:
    import urllib3
    urllib3.disable_warnings()
except ImportError:
    pass

try:
    ssl._create_default_https_context = ssl._create_unverified_context
except Exception:
    pass


class RerankerService:
    """Cross-Encoder 重排服务"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model_name = model_name
        self._model = None
        self._available: Optional[bool] = None
        self._loading = False
        self._load_lock = threading.Lock()

    def _load_model(self) -> bool:
        """加载重排模型（同步，可能阻塞 1.1GB 下载）"""
        if self._available is not None:
            return self._available

        with self._load_lock:
            if self._available is not None:
                return self._available
            if self._loading:
                # 已有线程在加载，不重复加载
                return False

            self._loading = True
            try:
                # 禁用 SSL 验证（与 embeddings.py 一致）
                import httpx
                original_init = httpx.Client.__init__

                def patched_init(self, *args, **kwargs):
                    kwargs.setdefault('verify', False)
                    return original_init(self, *args, **kwargs)

                httpx.Client.__init__ = patched_init

                from sentence_transformers import CrossEncoder
                print(f"[Reranker] 正在加载重排模型: {self.model_name}")

                self._model = CrossEncoder(
                    self.model_name,
                    device="cpu",
                    max_length=512,
                )

                # 测试推理
                test_score = self._model.predict([("测试", "测试")])
                self._available = True
                print(f"[Reranker] 重排模型加载成功 (测试分数: {float(test_score[0]):.4f})")

            except Exception as e:
                print(f"[Reranker] 重排模型加载失败，启用降级模式（按原始分数排序）: {e}")
                self._available = False
                self._model = None
            finally:
                self._loading = False

        return self._available

    def start_background_load(self):
        """启动后台异步加载（不阻塞当前线程）"""
        if self._available is not None or self._loading:
            return
        thread = threading.Thread(target=self._load_model, daemon=True, name="reranker-loader")
        thread.start()
        print(f"[Reranker] 已启动后台加载线程")

    def is_available(self) -> bool:
        """是否可用（不阻塞，加载中返回 False 降级）"""
        if self._loading:
            return False
        if self._available is None:
            # 不主动触发加载，由后台线程或显式调用 _load_model 触发
            return False
        return self._available

    def is_loaded(self) -> bool:
        """模型是否已加载（不触发懒加载，用于启动时统计）"""
        return self._available is True

    @property
    def is_loading(self) -> bool:
        """是否正在加载中"""
        return self._loading

    def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Dict]:
        """
        对候选文档进行重排
        Args:
            query: 查询文本
            documents: 候选文档列表（每个文档需有 content 字段）
            top_k: 返回前 K 个
            score_threshold: 分数阈值（低于此值过滤）
        Returns:
            重排后的文档列表（按相关性降序）
        """
        if not documents:
            return []

        # 模型不可用时，按原始分数排序
        if not self.is_available() or self._model is None:
            print(f"[Reranker] 降级模式：按原始分数排序 {len(documents)} 个文档")
            return sorted(documents, key=lambda x: x.get("score", 0), reverse=True)[:top_k]

        try:
            # 准备输入数据
            pairs = [(query, doc["content"]) for doc in documents]

            # 批量预测
            scores = self._model.predict(pairs, show_progress_bar=False)

            # 为每个文档添加 rerank_score
            scored_docs = []
            for doc, score in zip(documents, scores):
                rerank_score = float(score)
                doc = doc.copy()
                doc["rerank_score"] = rerank_score
                doc["original_score"] = doc.get("score", 0)
                doc["score"] = rerank_score  # 更新主分数为重排分数
                doc["retriever"] = doc.get("retriever", "") + "+rerank"

                if rerank_score >= score_threshold:
                    scored_docs.append(doc)

            # 按重排分数排序
            scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)

            print(f"[Reranker] 重排完成: {len(documents)} → {len(scored_docs)} 个文档 "
                  f"(top score: {scored_docs[0]['rerank_score']:.4f})" if scored_docs else
                  f"[Reranker] 重排完成: 无结果超过阈值 {score_threshold}")

            return scored_docs[:top_k]

        except Exception as e:
            print(f"[Reranker] 重排失败，回退到原始排序: {e}")
            return sorted(documents, key=lambda x: x.get("score", 0), reverse=True)[:top_k]

    def rerank_with_context(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5,
    ) -> List[Dict]:
        """
        带上下文的重排（使用父切片内容进行重排）
        如果文档有 parent_content，优先用 parent_content 重排（更大上下文）
        """
        if not documents:
            return []

        # 模型不可用时，按原始分数排序
        if not self.is_available() or self._model is None:
            return sorted(documents, key=lambda x: x.get("score", 0), reverse=True)[:top_k]

        try:
            # 优先用 parent_content 进行重排（如果有）
            pairs = []
            for doc in documents:
                content = doc.get("parent_content") or doc["content"]
                pairs.append((query, content))

            scores = self._model.predict(pairs, show_progress_bar=False)

            scored_docs = []
            for doc, score in zip(documents, scores):
                doc = doc.copy()
                doc["rerank_score"] = float(score)
                doc["original_score"] = doc.get("score", 0)
                doc["score"] = float(score)
                doc["retriever"] = doc.get("retriever", "") + "+rerank"
                scored_docs.append(doc)

            scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)

            print(f"[Reranker] 上下文重排完成: {len(documents)} → {len(scored_docs[:top_k])} 个文档")
            return scored_docs[:top_k]

        except Exception as e:
            print(f"[Reranker] 上下文重排失败: {e}")
            return sorted(documents, key=lambda x: x.get("score", 0), reverse=True)[:top_k]


# 全局单例
_reranker: RerankerService | None = None


def get_reranker() -> RerankerService:
    """获取重排服务单例"""
    global _reranker
    if _reranker is None:
        model_name = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
        _reranker = RerankerService(model_name=model_name)
    return _reranker
