"""
知识库服务：完整的 RAG 实现
对标国内大厂知识库产品的核心能力（阿里百炼 / 腾讯云知识库 / 飞书智能伙伴）：
    1. 多格式文档解析（PDF/Word/Excel/PPT/MD/TXT/HTML/JSON/XML/EPUB/RTF/EML/图片OCR）
    2. 智能切片（结构感知 + 父子切片 + Token 精确计量）
    3. 向量化（本地缓存 + 降级模式）
    4. 查询改写（LLM 扩展 + 规则回退 + 查询缓存）
    5. 混合检索（向量相似度 + BM25 关键词 + 多路召回）
    6. 重排序（RRF 融合 + Cross-Encoder 精排）
    7. 引用溯源（精确到段落、页码、字符位置）
    8. 元数据管理（文档增删改查 + SHA256 去重）
    9. 增量索引（避免全量重建）
"""
import os
import re
import json
import time
import shutil
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime

import chromadb
from chromadb.config import Settings

from backend.app.services.document_parser import DocumentParser, SUPPORTED_EXTENSIONS
from backend.app.services.text_splitter import SmartTextSplitter, Chunk, get_text_splitter
from backend.app.services.embeddings import get_embedding_service
from backend.app.services.reranker import get_reranker
from backend.app.services.query_rewriter import get_query_rewriter


# ============================================
# 中文停用词表（对标大厂 RAG 最佳实践）
# 过滤无意义高频词，提升 BM25 检索精度
# ============================================
STOP_WORDS = {
    # 代词
    "我", "你", "他", "她", "它", "我们", "你们", "他们", "她们", "它们",
    "这", "那", "这个", "那个", "这些", "那些", "这样", "那样",
    "什么", "怎么", "怎样", "如何", "为什么", "哪", "哪些", "哪个",
    "谁", "哪里", "哪儿", "多少",
    # 介词/连词/助词
    "的", "了", "和", "与", "及", "或", "以及", "并", "但是", "但",
    "在", "为", "对", "关于", "把", "被", "让", "使", "给",
    "从", "到", "向", "往", "于", "由", "根据", "按照", "依据",
    "之", "其", "此", "该", "本", "某", "各", "每",
    "着", "过", "地", "得", "吗", "呢", "吧", "啊", "哦", "嗯", "呀",
    "所", "所以", "因此", "因而", "由于", "既然",
    "如果", "假如", "只要", "只有", "除非", "无论", "不管",
    # 动词/虚词
    "是", "有", "没有", "无", "做", "干", "搞", "弄", "来", "去",
    "可以", "能够", "应该", "需要", "必须", "可能", "也许",
    "说", "看", "想", "觉得", "认为", "知道",
    "会", "能", "要", "想", "敢", "肯", "愿",
    # 副词
    "很", "非常", "十分", "特别", "尤其", "尤其", "更", "最", "比较",
    "都", "也", "还", "又", "再", "已经", "曾经", "正在", "将要",
    "就", "才", "便", "即", "立刻", "马上", "突然", "忽然",
    "不", "没", "别", "莫", "勿", "未", "非",
    # 量词/数词
    "个", "些", "点", "种", "类", "样",
    "一", "二", "三", "四", "五", "六", "七", "八", "九", "十",
    "百", "千", "万", "亿", "两", "几", "多少",
    # 其他常见词
    "等", "等等", "之类", "什么的", "之类的",
    "的话", "的话", "的话",
    "现在", "目前", "刚才", "已经", "马上", "以后", "以前",
    "上", "下", "左", "右", "前", "后", "里", "外", "中", "内",
    "上面", "下面", "里面", "外面", "前面", "后面", "中间",
}


class KnowledgeBaseService:
    """企业级 RAG 知识库服务"""

    def __init__(self):
        # 目录配置
        self.persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./backend/knowledge_base/chroma_db")
        self.doc_dir = os.getenv("KNOWLEDGE_BASE_DIR", "./backend/knowledge_base/documents")
        self.meta_file = os.path.join(self.persist_dir, "documents_meta.json")

        # 切片配置
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "500"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "50"))
        self.retrieve_top_k = int(os.getenv("RETRIEVE_TOP_K", "5"))

        # 检索配置
        self.vector_weight = float(os.getenv("VECTOR_WEIGHT", "0.7"))  # 向量检索权重
        self.bm25_weight = float(os.getenv("BM25_WEIGHT", "0.3"))     # BM25 权重
        self.rerank_top_k = int(os.getenv("RERANK_TOP_K", "3"))       # 重排序后保留数量

        # 新增功能开关
        self.enable_rerank = os.getenv("ENABLE_RERANK", "true").lower() == "true"
        self.enable_query_rewrite = os.getenv("ENABLE_QUERY_REWRITE", "true").lower() == "true"
        self.enable_parent_child = os.getenv("ENABLE_PARENT_CHILD", "true").lower() == "true"
        self.use_parent_context = os.getenv("USE_PARENT_CONTEXT", "true").lower() == "true"  # 重排时用父切片
        self.rerank_score_threshold = float(os.getenv("RERANK_SCORE_THRESHOLD", "0.0"))

        # 服务依赖
        self.parser = DocumentParser()
        self.splitter = SmartTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            enable_parent_child=self.enable_parent_child,
            use_token_count=os.getenv("USE_TOKEN_COUNT", "true").lower() == "true",
        )
        self.embedding = get_embedding_service()
        self.reranker = get_reranker()
        self.query_rewriter = get_query_rewriter()

        # BM25 索引
        self._bm25 = None
        self._bm25_chunks: List[Dict] = []  # 用于 BM25 的文档映射

        # 内存中的文档分块（降级模式 + BM25 用）
        self._all_chunks: List[Dict] = []

        # 文档元数据
        self._documents_meta: Dict[str, Dict] = {}

        # 文件哈希索引（用于去重）
        self._file_hash_index: Dict[str, str] = {}  # hash -> doc_id

        # 初始化目录
        Path(self.doc_dir).mkdir(parents=True, exist_ok=True)
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

        # 初始化 ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="knowledge_base",
            metadata={"hnsw:space": "cosine"},
        )

        # 加载文档元数据
        self._load_documents_meta()

        # 构建文件哈希索引
        self._rebuild_hash_index()

        # 如果有切片数据，重建 BM25 索引
        if self._all_chunks:
            self._rebuild_bm25()

    def _rebuild_hash_index(self):
        """从元数据重建文件哈希索引"""
        self._file_hash_index = {}
        for doc_id, meta in self._documents_meta.items():
            file_hash = meta.get("file_hash")
            if file_hash:
                self._file_hash_index[file_hash] = doc_id

    @staticmethod
    def _compute_file_hash(file_path: str) -> str:
        """计算文件 SHA256 哈希（用于去重）"""
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            while True:
                chunk = f.read(8192)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def check_duplicate(self, file_path: str) -> Optional[Dict]:
        """
        检查文件是否已存在（基于 SHA256 哈希）
        Returns: 已存在文档的元数据，None 表示未重复
        """
        try:
            file_hash = self._compute_file_hash(file_path)
            doc_id = self._file_hash_index.get(file_hash)
            if doc_id and doc_id in self._documents_meta:
                return self._documents_meta[doc_id]
        except Exception as e:
            print(f"[知识库] 文件哈希计算失败: {e}")
        return None

    # ============================================
    # 1. 文档元数据管理
    # ============================================

    def _load_documents_meta(self):
        """加载文档元数据和切片数据"""
        if os.path.exists(self.meta_file):
            try:
                with open(self.meta_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    # 兼容旧格式（直接是 dict）和新格式（包含 meta 和 chunks）
                    if "documents_meta" in data:
                        self._documents_meta = data["documents_meta"]
                        self._all_chunks = data.get("chunks", [])
                    else:
                        self._documents_meta = data
                print(f"[知识库] 加载元数据: {len(self._documents_meta)} 篇文档, {len(self._all_chunks)} 个切片")
            except Exception as e:
                print(f"[知识库] 加载文档元数据失败: {e}")
                self._documents_meta = {}
                self._all_chunks = []

    def _save_documents_meta(self):
        """保存文档元数据和切片数据"""
        try:
            data = {
                "documents_meta": self._documents_meta,
                "chunks": self._all_chunks,
            }
            with open(self.meta_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[知识库] 保存文档元数据失败: {e}")

    # ============================================
    # 2. 文档加载和索引
    # ============================================

    def add_document(self, file_path: str, doc_id: Optional[str] = None, skip_duplicate_check: bool = False) -> Dict:
        """
        添加单个文档到知识库
        流程：解析 → 切片 → 向量化 → 入库
        返回: 文档元数据
        """
        start_time = time.time()
        file_path = str(file_path)
        file_name = Path(file_path).name
        file_ext = Path(file_path).suffix.lower()

        # 计算文件哈希（用于去重）
        file_hash = self._compute_file_hash(file_path)

        # 检查重复
        if not skip_duplicate_check:
            existing = self._file_hash_index.get(file_hash)
            if existing and existing in self._documents_meta:
                existing_meta = self._documents_meta[existing]
                print(f"[知识库] 文件已存在（哈希重复）: {file_name} → 已有文档 {existing}")
                return {**existing_meta, "duplicate": True}

        # 生成文档 ID
        if doc_id is None:
            doc_id = f"doc_{int(time.time())}_{abs(hash(file_name)) % 10000}"

        # 检查是否已存在
        if doc_id in self._documents_meta:
            print(f"[知识库] 文档已存在: {doc_id}, 将先删除旧版本")
            self.delete_document(doc_id)

        # 1. 解析文档
        print(f"[知识库] 解析文档: {file_name}")
        parsed = self.parser.parse(file_path)
        content = parsed["content"]
        metadata = parsed["metadata"]

        if not content.strip():
            raise ValueError(f"文档内容为空: {file_name}")

        # 2. 切片（含父子切片、结构感知、Token 计量）
        print(f"[知识库] 切片文档: {file_name}")
        chunks = self.splitter.split_document(parsed, source=file_name)

        if not chunks:
            raise ValueError(f"切片结果为空: {file_name}")

        # 3. 向量化
        print(f"[知识库] 向量化 {len(chunks)} 个片段")
        chunk_texts = [c.content for c in chunks]
        embeddings = self.embedding.encode(chunk_texts, show_progress=True)

        # 4. 入库 ChromaDB
        chunk_ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        chunk_metadatas = [
            {
                "doc_id": doc_id,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "page": c.page,
                "section": c.section or "",
                "token_count": c.token_count,
                "chunk_type": c.chunk_type,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "parent_id": c.parent_id or "",
            }
            for c in chunks
        ]

        self.collection.add(
            ids=chunk_ids,
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=chunk_metadatas,
        )

        # 5. 更新内存索引（BM25 用 + 父切片内容存储）
        for i, chunk in enumerate(chunks):
            self._all_chunks.append({
                "id": chunk_ids[i],
                "doc_id": doc_id,
                "content": chunk.content,
                "source": chunk.source,
                "page": chunk.page,
                "section": chunk.section,
                "chunk_index": chunk.chunk_index,
                "chunk_type": chunk.chunk_type,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "parent_id": chunk.parent_id,
                "parent_content": chunk.parent_content,
                "token_count": chunk.token_count,
            })

        # 6. 重建 BM25 索引
        self._rebuild_bm25()

        # 7. 保存文档元数据
        elapsed = time.time() - start_time
        doc_meta = {
            "doc_id": doc_id,
            "file_name": file_name,
            "file_path": file_path,
            "file_ext": file_ext,
            "file_size": os.path.getsize(file_path),
            "file_hash": file_hash,
            "upload_time": datetime.now().isoformat(),
            "chunk_count": len(chunks),
            "char_count": len(content),
            "token_count": sum(c.token_count for c in chunks),
            "index_time": elapsed,
            "metadata": metadata,
            "features": {
                "parent_child": self.enable_parent_child,
                "rerank_enabled": self.enable_rerank,
                "query_rewrite": self.enable_query_rewrite,
            },
        }
        self._documents_meta[doc_id] = doc_meta
        self._file_hash_index[file_hash] = doc_id
        self._save_documents_meta()

        print(f"[知识库] 文档入库完成: {file_name} → {len(chunks)} 片段, 耗时 {elapsed:.2f}s")
        return doc_meta

    def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        if doc_id not in self._documents_meta:
            return False

        # 从 ChromaDB 删除
        try:
            self.collection.delete(where={"doc_id": doc_id})
        except Exception as e:
            print(f"[知识库] ChromaDB 删除失败: {e}")

        # 从内存索引删除
        self._all_chunks = [c for c in self._all_chunks if c["doc_id"] != doc_id]

        # 删除元数据
        doc_meta = self._documents_meta.pop(doc_id)
        # 从哈希索引中删除
        file_hash = doc_meta.get("file_hash")
        if file_hash and self._file_hash_index.get(file_hash) == doc_id:
            del self._file_hash_index[file_hash]
        self._save_documents_meta()

        # 删除原始文件
        if os.path.exists(doc_meta.get("file_path", "")):
            try:
                os.remove(doc_meta["file_path"])
            except Exception:
                pass

        # 重建 BM25
        self._rebuild_bm25()

        print(f"[知识库] 文档已删除: {doc_id}")
        return True

    def get_document_chunks(self, doc_id: str, limit: int = 20, offset: int = 0) -> Dict:
        """
        获取文档的切片预览（用于前端展示）
        Returns: {
            "doc_id": doc_id,
            "total_chunks": int,
            "chunks": [{"content": ..., "section": ..., "page": ..., ...}]
        }
        """
        if doc_id not in self._documents_meta:
            return {"doc_id": doc_id, "total_chunks": 0, "chunks": []}

        doc_chunks = [c for c in self._all_chunks if c["doc_id"] == doc_id]
        doc_chunks.sort(key=lambda x: x.get("chunk_index", 0))

        total = len(doc_chunks)
        paged = doc_chunks[offset:offset + limit]

        return {
            "doc_id": doc_id,
            "total_chunks": total,
            "offset": offset,
            "limit": limit,
            "chunks": [
                {
                    "id": c["id"],
                    "chunk_index": c.get("chunk_index", 0),
                    "content": c["content"][:500] + "..." if len(c["content"]) > 500 else c["content"],
                    "full_content_length": len(c["content"]),
                    "section": c.get("section", ""),
                    "page": c.get("page", 1),
                    "chunk_type": c.get("chunk_type", "text"),
                    "token_count": c.get("token_count", 0),
                    "has_parent": bool(c.get("parent_content")),
                }
                for c in paged
            ],
        }

    def list_documents(self) -> List[Dict]:
        """列出所有文档"""
        return list(self._documents_meta.values())

    def get_document_info(self, doc_id: str) -> Optional[Dict]:
        """获取单个文档信息"""
        return self._documents_meta.get(doc_id)

    # ============================================
    # 3. BM25 索引管理
    # ============================================

    def _rebuild_bm25(self):
        """重建 BM25 索引（使用完整分词，保留停用词以匹配查询）"""
        if not self._all_chunks:
            self._bm25 = None
            return

        try:
            from rank_bm25 import BM25Okapi
            # 索引分词保留所有词（含停用词），查询时再过滤
            # 这样可以保证查询词能匹配到索引中的位置
            tokenized_corpus = [self._tokenize_for_index(c["content"]) for c in self._all_chunks]
            self._bm25 = BM25Okapi(tokenized_corpus)
            self._bm25_chunks = self._all_chunks.copy()

            # 修复 BM25Okapi 的 idf=0 bug
            # rank_bm25 的 get_scores 使用 `self.idf.get(q) or 0`
            # 当 idf=0.0 时（词在恰好一半文档中出现），0.0 是 falsy，会被替换为 0
            # 导致该词的 BM25 分数始终为 0，无法参与检索
            # 修复：将 idf<=0 的词设为一个小的正数 eps
            eps = self._bm25.epsilon * self._bm25.average_idf
            if eps <= 0:
                eps = 0.1  # 兜底：average_idf 为负时用固定值
            fixed_count = 0
            for word, idf in list(self._bm25.idf.items()):
                if idf <= 0:
                    self._bm25.idf[word] = eps
                    fixed_count += 1

            print(f"[知识库] BM25 索引重建完成: {len(self._all_chunks)} 个文档, "
                  f"平均词数 {sum(len(t) for t in tokenized_corpus) / len(tokenized_corpus):.1f}, "
                  f"修复 {fixed_count} 个零/负 IDF 词")
        except Exception as e:
            print(f"[知识库] BM25 索引重建失败: {e}")
            self._bm25 = None

    def _tokenize(self, text: str, filter_stopwords: bool = True) -> List[str]:
        """
        中文分词（jieba + 停用词过滤 + 标点过滤）
        - filter_stopwords=True: 过滤停用词（用于 BM25 检索，提升精度）
        - filter_stopwords=False: 保留停用词（用于建立 BM25 索引，保证一致性）
        """
        try:
            import jieba
            tokens = list(jieba.cut(text, cut_all=False))
            result = []
            for t in tokens:
                t = t.strip().lower()
                if not t:
                    continue
                # 过滤纯标点/空白/数字符号
                if re.match(r"^[\s\W]+$", t):
                    continue
                # 过滤停用词
                if filter_stopwords and t in STOP_WORDS:
                    continue
                # 过滤单字停用词（单字往往是虚词）
                if filter_stopwords and len(t) == 1 and t in STOP_WORDS:
                    continue
                result.append(t)
            return result
        except ImportError:
            # jieba 不可用时回退到 2-gram
            segments = re.findall(r"[\u4e00-\u9fa5]+|[a-zA-Z]+|\d+", text.lower())
            tokens = []
            for seg in segments:
                if re.match(r"[a-zA-Z]+", seg) or re.match(r"\d+", seg):
                    if not (filter_stopwords and seg in STOP_WORDS):
                        tokens.append(seg)
                else:
                    if len(seg) == 1:
                        tokens.append(seg)
                    else:
                        for i in range(len(seg) - 1):
                            tokens.append(seg[i:i + 2])
            return tokens

    def _tokenize_for_index(self, text: str) -> List[str]:
        """建立 BM25 索引用的分词（保留停用词，保证查询时能匹配）"""
        return self._tokenize(text, filter_stopwords=False)

    def _tokenize_for_query(self, text: str) -> List[str]:
        """
        查询用的分词（过滤停用词 + 关键词扩展）
        返回: 关键词列表（去除无意义词，提升检索精度）
        """
        # 1. jieba 分词 + 停用词过滤
        tokens = self._tokenize(text, filter_stopwords=True)

        # 2. 如果过滤后 token 太少（<=1），用 jieba.extract_tags 提取关键词
        if len(tokens) <= 1:
            try:
                import jieba.analyse
                keywords = jieba.analyse.extract_tags(
                    text, topK=10, withWeight=False, allowPOS=(
                        "n", "nr", "ns", "nt", "nz", "v", "vn", "vg",
                        "a", "an", "i", "l", "g", "j",
                    ),
                )
                if keywords:
                    tokens = [k.lower() for k in keywords if k.strip()]
            except Exception:
                pass

        # 3. 如果还是空，回退到原始分词（不过滤停用词）
        if not tokens:
            tokens = self._tokenize(text, filter_stopwords=False)

        return tokens

    # ============================================
    # 4. 混合检索（向量 + BM25）
    # ============================================

    def _vector_search(self, question: str, top_k: int) -> List[Dict]:
        """向量相似度检索"""
        if self.collection.count() == 0:
            return []

        query_embedding = self.embedding.encode_single(question)

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )

            docs = []
            for i in range(len(results["ids"][0])):
                distance = results["distances"][0][i]
                # Cosine distance → similarity
                similarity = 1 - distance
                docs.append({
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "source": results["metadatas"][0][i].get("source", ""),
                    "page": results["metadatas"][0][i].get("page", 1),
                    "section": results["metadatas"][0][i].get("section", ""),
                    "doc_id": results["metadatas"][0][i].get("doc_id", ""),
                    "score": similarity,
                    "retriever": "vector",
                })
            return docs
        except Exception as e:
            print(f"[知识库] 向量检索失败: {e}")
            return []

    def _bm25_search(self, question: str, top_k: int) -> List[Dict]:
        """
        BM25 关键词检索（带停用词过滤和智能归一化）
        - 使用 jieba 分词 + 停用词过滤
        - max-normalization（避免所有切片分数相近时归一化为 0）
        - 添加分数阈值过滤低质量结果
        """
        if self._bm25 is None or not self._bm25_chunks:
            return []

        try:
            # 1. 查询分词（过滤停用词）
            tokenized_query = self._tokenize_for_query(question)
            if not tokenized_query:
                print(f"[知识库] BM25 查询分词为空: {question}")
                return []

            # 2. BM25 打分
            scores = self._bm25.get_scores(tokenized_query)

            # 3. 排序（降序）
            import numpy as np
            top_indices = np.argsort(scores)[::-1][:top_k * 2]  # 多取一些用于阈值过滤

            # 4. 智能归一化
            max_score = float(np.max(scores)) if len(scores) > 0 else 0.0
            min_score = float(np.min(scores)) if len(scores) > 0 else 0.0

            # 4.1 如果所有分数都为 0 或负数，说明查询词未命中
            if max_score <= 0:
                print(f"[知识库] BM25 无匹配: 查询={question}, tokens={tokenized_query}")
                return []

            # 4.2 使用 max-normalization（不使用 min-max，避免所有切片归一化为 0）
            # 当所有切片分数相近时（max≈min），归一化为 1.0（说明都匹配）
            score_range = max_score - min_score
            if score_range < 1e-6:
                # 所有切片分数相同（说明都包含查询词）
                normalize = lambda s: 1.0 if s > 0 else 0.0
            else:
                # 标准归一化：(score - min) / (max - min)
                normalize = lambda s: (s - min_score) / score_range

            docs = []
            for idx in top_indices:
                raw_score = float(scores[idx])
                if raw_score <= 0:
                    continue  # 跳过 0 分或负分

                normalized_score = normalize(raw_score)

                # 阈值过滤：归一化后分数 < 0.1 视为低质量
                if normalized_score < 0.1:
                    continue

                chunk = self._bm25_chunks[idx]
                docs.append({
                    "id": chunk["id"],
                    "content": chunk["content"],
                    "source": chunk.get("source", ""),
                    "page": chunk.get("page", 1),
                    "section": chunk.get("section", ""),
                    "doc_id": chunk.get("doc_id", ""),
                    "score": float(normalized_score),
                    "raw_score": raw_score,
                    "retriever": "bm25",
                    "query_tokens": tokenized_query,
                })

                if len(docs) >= top_k:
                    break

            print(f"[知识库] BM25 检索: 查询={question}, tokens={tokenized_query}, "
                  f"命中 {len(docs)}/{len(self._bm25_chunks)} (max_score={max_score:.3f})")
            return docs
        except Exception as e:
            print(f"[知识库] BM25 检索失败: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _rrf_fusion(self, vector_results: List[Dict], bm25_results: List[Dict], k: int = 60) -> List[Dict]:
        """
        Reciprocal Rank Fusion (RRF) 融合算法
        将向量检索和 BM25 检索的结果融合
        """
        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict] = {}

        # 向量检索结果
        for rank, doc in enumerate(vector_results):
            doc_id = doc["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + self.vector_weight / (k + rank + 1)
            chunk_map[doc_id] = doc

        # BM25 检索结果
        for rank, doc in enumerate(bm25_results):
            doc_id = doc["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + self.bm25_weight / (k + rank + 1)
            if doc_id not in chunk_map:
                chunk_map[doc_id] = doc

        # 按 RRF 分数排序
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        results = []
        for doc_id in sorted_ids:
            doc = chunk_map[doc_id].copy()
            doc["rrf_score"] = rrf_scores[doc_id]
            doc["score"] = rrf_scores[doc_id]
            doc["retriever"] = "hybrid"
            results.append(doc)

        return results

    def _keyword_fallback(self, question: str, top_k: int) -> List[Dict]:
        """
        降级模式：纯关键词匹配
        - 使用 jieba 分词提取关键词（停用词过滤）
        - 多个关键词命中加权
        - 章节标题命中加权
        """
        # 1. 提取关键词（jieba 分词 + 停用词过滤）
        keywords = self._tokenize_for_query(question)
        if not keywords:
            # 兜底：正则提取
            import re
            keywords = re.findall(r"[\u4e00-\u9fa5]{2,}|[a-zA-Z]+", question.lower())
        if not keywords:
            keywords = [question]

        print(f"[知识库] 关键词匹配: 查询={question}, keywords={keywords}")

        scored = []
        for chunk in self._all_chunks:
            content_lower = chunk["content"].lower()
            section = chunk.get("section", "").lower()
            score = 0.0

            for kw in keywords:
                kw_lower = kw.lower()
                if not kw_lower:
                    continue
                # 内容命中
                count = content_lower.count(kw_lower)
                if count > 0:
                    # 词频加权（对数避免长文档优势过大）
                    score += (1 + count) * 1.0
                # 章节标题命中（额外加权）
                if section and kw_lower in section:
                    score += 2.0

            if score > 0:
                scored.append({
                    "id": chunk["id"],
                    "content": chunk["content"],
                    "source": chunk.get("source", ""),
                    "page": chunk.get("page", 1),
                    "section": chunk.get("section", ""),
                    "doc_id": chunk.get("doc_id", ""),
                    "score": float(score),
                    "retriever": "keyword",
                    "query_tokens": keywords,
                })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def query(self, question: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        混合检索查询
        Args:
            question: 查询问题
            top_k: 返回数量（默认使用配置值）
        Returns:
            List[Dict]: 检索结果
        """
        if top_k is None:
            top_k = self.retrieve_top_k

        if not self._all_chunks:
            return []

        # 如果 Embedding 不可用，优先用 BM25（比关键词匹配更准）
        if not self.embedding.is_available():
            if self._bm25 is not None:
                print("[知识库] Embedding 不可用，使用 BM25 检索")
                bm25_results = self._bm25_search(question, top_k)
                if bm25_results:
                    return bm25_results
                # BM25 无结果时回退到关键词
                print("[知识库] BM25 无结果，使用关键词检索")
            else:
                print("[知识库] Embedding 和 BM25 都不可用，使用关键词检索")
            return self._keyword_fallback(question, top_k)

        # 混合检索
        search_k = top_k * 3  # 多检索一些，给 RRF 融合用
        vector_results = self._vector_search(question, search_k)
        bm25_results = self._bm25_search(question, search_k)

        if not vector_results and not bm25_results:
            # 向量和 BM25 都无结果，尝试关键词
            return self._keyword_fallback(question, top_k)

        if not vector_results:
            # 只有 BM25 结果
            results = bm25_results[:top_k]
        elif not bm25_results:
            # 只有向量结果
            results = vector_results[:top_k]
        else:
            # RRF 融合
            results = self._rrf_fusion(vector_results, bm25_results)[:top_k]

        print(f"[知识库] 混合检索: 向量 {len(vector_results)} + BM25 {len(bm25_results)} → 返回 {len(results)} 片段")
        return results

    async def query_enhanced(self, question: str, top_k: Optional[int] = None) -> Dict:
        """
        增强版检索：查询改写 → 多路召回 → RRF 融合 → Cross-Encoder 重排
        对标大厂 RAG 完整检索管线

        Returns: {
            "question": 原始问题,
            "rewrite_info": 查询改写信息,
            "results": 检索结果（含引用元数据）,
            "rerank_used": 是否使用了重排,
            "rewrite_used": 是否使用了查询改写,
        }
        """
        if top_k is None:
            top_k = self.retrieve_top_k

        if not self._all_chunks:
            return {
                "question": question,
                "rewrite_info": None,
                "results": [],
                "rerank_used": False,
                "rewrite_used": False,
            }

        # ===== 1. 查询改写 =====
        rewrite_info = None
        effective_query = question
        all_queries = [question]

        if self.enable_query_rewrite:
            try:
                rewrite_info = await self.query_rewriter.rewrite(question)
                all_queries = self.query_rewriter.get_all_queries(rewrite_info)
                # BM25 用扩展查询（含同义词）
                effective_query = rewrite_info.get("expanded_query") or question
                print(f"[知识库] 查询改写: {question} → {len(all_queries)} 个查询")
            except Exception as e:
                print(f"[知识库] 查询改写失败: {e}")

        # ===== 2. 多路召回 =====
        search_k = top_k * 3

        # 主查询的向量 + BM25 召回
        vector_results = self._vector_search(question, search_k) if self.embedding.is_available() else []
        bm25_results = self._bm25_search(effective_query, search_k)

        # 改写查询的 BM25 召回（多路）
        if len(all_queries) > 1:
            extra_bm25 = []
            seen_ids = set(r["id"] for r in bm25_results)
            for q in all_queries[1:]:
                if q == question:
                    continue
                sub_results = self._bm25_search(q, top_k)
                for r in sub_results:
                    if r["id"] not in seen_ids:
                        extra_bm25.append(r)
                        seen_ids.add(r["id"])
            bm25_results.extend(extra_bm25)

        # ===== 3. RRF 融合 =====
        if vector_results and bm25_results:
            merged = self._rrf_fusion(vector_results, bm25_results)
        elif vector_results:
            merged = vector_results
        elif bm25_results:
            merged = bm25_results
        else:
            # 全部为空，使用关键词回退
            merged = self._keyword_fallback(question, search_k)

        # 保留更多候选给重排（top_k * 3）
        candidates = merged[:search_k]

        # 补充引用溯源元数据（从 _all_chunks 中查找）
        chunk_map = {c["id"]: c for c in self._all_chunks}
        for c in candidates:
            chunk_data = chunk_map.get(c["id"])
            if chunk_data:
                c["chunk_type"] = chunk_data.get("chunk_type", "text")
                c["char_start"] = chunk_data.get("char_start", 0)
                c["char_end"] = chunk_data.get("char_end", 0)
                c["parent_id"] = chunk_data.get("parent_id")
                c["parent_content"] = chunk_data.get("parent_content")
                c["token_count"] = chunk_data.get("token_count", 0)

        # ===== 4. Cross-Encoder 重排 =====
        rerank_used = False
        if self.enable_rerank and len(candidates) > 1:
            try:
                if self.use_parent_context:
                    # 用父切片内容重排（更大上下文）
                    final_results = self.reranker.rerank_with_context(
                        question, candidates, top_k=top_k
                    )
                else:
                    final_results = self.reranker.rerank(
                        question, candidates, top_k=top_k,
                        score_threshold=self.rerank_score_threshold,
                    )
                rerank_used = self.reranker.is_available()
            except Exception as e:
                print(f"[知识库] 重排失败，使用原始排序: {e}")
                final_results = candidates[:top_k]
        else:
            final_results = candidates[:top_k]

        # ===== 5. 生成引用信息 =====
        for r in final_results:
            r["citation"] = self._build_citation(r)

        print(f"[知识库] 增强检索: 改写={len(all_queries)}查询, "
              f"召回={len(candidates)}, 重排={rerank_used}, 返回={len(final_results)}")

        return {
            "question": question,
            "rewrite_info": {
                "method": rewrite_info.get("method") if rewrite_info else "none",
                "keywords": rewrite_info.get("keywords", []) if rewrite_info else [],
                "rewrites": rewrite_info.get("rewrites", []) if rewrite_info else [],
            } if rewrite_info else None,
            "results": final_results,
            "rerank_used": rerank_used,
            "rewrite_used": rewrite_info is not None,
        }

    def _build_citation(self, result: Dict) -> Dict:
        """
        构建引用信息（用于前端展示）
        包含：来源、页码、章节、字符位置、匹配片段
        """
        content = result.get("content", "")
        # 提取前 100 字符作为预览片段
        preview = content[:100].replace("\n", " ").strip()
        if len(content) > 100:
            preview += "..."

        return {
            "source": result.get("source", ""),
            "page": result.get("page", 1),
            "section": result.get("section", ""),
            "chunk_type": result.get("chunk_type", "text"),
            "char_start": result.get("char_start", 0),
            "char_end": result.get("char_end", 0),
            "preview": preview,
            "has_parent_context": bool(result.get("parent_content")),
        }

    # ============================================
    # 5. 索引管理
    # ============================================

    def index_documents(self, force_rebuild: bool = False) -> int:
        """
        扫描文档目录，索引所有文档
        Args:
            force_rebuild: 是否强制全量重建
        Returns: 索引的文档片段数量
        """
        if force_rebuild:
            print("[知识库] 强制全量重建...")
            self._clear_all()

        # 扫描文档目录
        doc_path = Path(self.doc_dir)
        if not doc_path.exists():
            print(f"[知识库] 文档目录不存在: {self.doc_dir}")
            return 0

        # 找出所有支持的文档
        new_files = []
        for ext in SUPPORTED_EXTENSIONS:
            for file_path in doc_path.rglob(f"*{ext}"):
                # 检查是否已索引
                already_indexed = any(
                    meta.get("file_path") == str(file_path)
                    for meta in self._documents_meta.values()
                )
                if not already_indexed:
                    new_files.append(file_path)

        if not new_files:
            chunk_count = self.collection.count()
            print(f"[知识库] 没有新文档需要索引, 当前 {chunk_count} 个片段")
            return chunk_count if self.embedding.is_available() else len(self._all_chunks)

        # 索引新文档
        for file_path in new_files:
            try:
                self.add_document(str(file_path))
            except Exception as e:
                print(f"[知识库] 文档索引失败 {file_path.name}: {e}")

        total = self.collection.count() if self.embedding.is_available() else len(self._all_chunks)
        print(f"[知识库] 索引完成: 共 {total} 个片段")
        return total

    def _clear_all(self):
        """清空所有索引"""
        try:
            self.chroma_client.delete_collection("knowledge_base")
        except Exception:
            pass
        self.collection = self.chroma_client.get_or_create_collection(
            name="knowledge_base",
            metadata={"hnsw:space": "cosine"},
        )
        self._all_chunks = []
        self._documents_meta = {}
        self._file_hash_index = {}
        self._bm25 = None
        self._bm25_chunks = []
        self._save_documents_meta()

    def get_stats(self) -> Dict:
        """获取知识库统计信息（对标大厂知识库面板）"""
        # 统计切片类型分布
        chunk_type_stats = {}
        total_tokens = 0
        parent_child_count = 0
        for c in self._all_chunks:
            chunk_type = c.get("chunk_type", "text")
            chunk_type_stats[chunk_type] = chunk_type_stats.get(chunk_type, 0) + 1
            total_tokens += c.get("token_count", 0)
            if c.get("parent_content"):
                parent_child_count += 1

        return {
            "total_documents": len(self._documents_meta),
            "total_chunks": self.collection.count() if self.embedding.is_loaded() else len(self._all_chunks),
            "total_tokens": total_tokens,
            "embedding_available": self.embedding.is_loaded(),
            "embedding_model": self.embedding.model_name,
            "embedding_dimension": self.embedding.dimension,
            "bm25_available": self._bm25 is not None,
            "rerank_available": self.reranker.is_loaded() if self.enable_rerank else False,
            "rerank_enabled": self.enable_rerank,
            "rerank_model": self.reranker.model_name if self.enable_rerank else "",
            "query_rewrite_enabled": self.enable_query_rewrite,
            "parent_child_enabled": self.enable_parent_child,
            "parent_child_count": parent_child_count,
            "chunk_type_stats": chunk_type_stats,
            "cache_stats": self.query_rewriter.cache.stats() if self.enable_query_rewrite else None,
            "documents": [
                {
                    "doc_id": meta["doc_id"],
                    "file_name": meta["file_name"],
                    "file_ext": meta.get("file_ext", ""),
                    "file_size": meta.get("file_size", 0),
                    "chunk_count": meta["chunk_count"],
                    "token_count": meta.get("token_count", 0),
                    "upload_time": meta["upload_time"],
                    "file_hash": meta.get("file_hash", "")[:16] + "..." if meta.get("file_hash") else "",
                }
                for meta in self._documents_meta.values()
            ],
        }


# 全局单例
_kb_service: KnowledgeBaseService | None = None


def get_knowledge_base_service() -> KnowledgeBaseService:
    """获取知识库服务单例"""
    global _kb_service
    if _kb_service is None:
        _kb_service = KnowledgeBaseService()
    return _kb_service
