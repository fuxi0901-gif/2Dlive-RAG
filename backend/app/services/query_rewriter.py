"""
查询改写服务（对标大厂 RAG 检索前置阶段）

核心能力：
    1. 查询扩展：LLM 生成同义/相关查询，提升召回率
    2. 查询改写：将口语化问题改写为检索友好的形式
    3. 关键词提取：jieba 提取核心关键词
    4. 查询缓存：避免重复计算（LRU + TTL）

对标产品：
    - 阿里百炼：查询改写 + 多路召回
    - 腾讯云知识库：查询扩展
    - OpenAI：查询重写 API

降级策略：
    - LLM 不可用时，使用规则改写（jieba 关键词 + 同义词扩展）
"""
import os
import re
import time
import json
import hashlib
from typing import List, Dict, Optional, Tuple
from collections import OrderedDict


# ============================================
# 查询缓存（LRU + TTL）
# ============================================
class QueryCache:
    """带 TTL 的 LRU 缓存"""

    def __init__(self, max_size: int = 1000, ttl: int = 3600):
        """
        Args:
            max_size: 最大缓存条目数
            ttl: 缓存存活时间（秒），默认 1 小时
        """
        self.max_size = max_size
        self.ttl = ttl
        self._cache: OrderedDict = OrderedDict()  # key -> (value, expire_time)

    def _make_key(self, query: str, action: str = "") -> str:
        """生成缓存键"""
        raw = f"{action}:{query}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def get(self, query: str, action: str = "") -> Optional[any]:
        """获取缓存"""
        key = self._make_key(query, action)
        if key in self._cache:
            value, expire_time = self._cache[key]
            if time.time() < expire_time:
                # 命中，移到末尾（LRU）
                self._cache.move_to_end(key)
                return value
            else:
                # 过期，删除
                del self._cache[key]
        return None

    def set(self, query: str, value: any, action: str = ""):
        """设置缓存"""
        key = self._make_key(query, action)
        self._cache[key] = (value, time.time() + self.ttl)
        self._cache.move_to_end(key)

        # 清理过期 + 超出大小
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)

    def clear(self):
        """清空缓存"""
        self._cache.clear()

    def stats(self) -> Dict:
        """缓存统计"""
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "ttl": self.ttl,
        }


# ============================================
# 简单同义词表（规则改写用）
# ============================================
SYNONYMS = {
    # 公司/组织
    "公司": ["企业", "机构", "单位", "组织"],
    "企业": ["公司", "机构"],
    # 产品/服务
    "产品": ["服务", "方案", "解决方案"],
    "功能": ["特性", "特点", "能力"],
    "服务": ["产品", "方案"],
    # 时间
    "什么时候": ["何时", "哪一年", "哪年"],
    "多久": ["多长时间", "多少时间"],
    "现在": ["目前", "当前"],
    # 地点
    "哪里": ["何处", "什么地方"],
    "哪儿": ["哪里", "何处"],
    # 人物
    "谁": ["哪位", "什么人"],
    # 数量
    "多少": ["几何", "几"],
    "几个": ["多少"],
    # 动作
    "怎么": ["如何", "怎样"],
    "怎样": ["如何", "怎么"],
    "如何": ["怎么", "怎样"],
    "做什么": ["干什么", "做啥", "干啥"],
    "干的": ["做的", "干的"],
    # 联系
    "联系方式": ["电话", "邮箱", "联系方法", "怎么联系"],
    "电话": ["联系方式", "手机", "座机"],
    "邮箱": ["邮件", "电子邮件", "E-mail"],
}

# 中文停用词（查询扩展时过滤）
QUERY_STOP_WORDS = {
    "的", "了", "和", "与", "及", "或", "在", "为", "对", "把", "被",
    "是", "有", "没", "不", "也", "都", "就", "还", "又", "再",
    "我", "你", "他", "她", "它", "我们", "你们", "他们",
    "这", "那", "这个", "那个", "这些", "那些",
    "什么", "怎么", "怎样", "如何", "为什么", "哪", "哪些",
    "吗", "呢", "吧", "啊", "哦", "嗯", "呀",
    "一", "个", "些", "点",
}


class QueryRewriter:
    """查询改写服务"""

    def __init__(self):
        self.cache = QueryCache(max_size=1000, ttl=3600)
        self._llm = None
        self._llm_checked = False

    def _get_llm(self):
        """获取 LLM 服务（懒加载）"""
        if not self._llm_checked:
            self._llm_checked = True
            try:
                from backend.app.services.llm import get_llm_service
                llm = get_llm_service()
                if llm.is_ready():
                    self._llm = llm
                    print("[QueryRewriter] LLM 可用，将使用 LLM 进行查询扩展")
                else:
                    print("[QueryRewriter] LLM 不可用，将使用规则改写")
            except Exception as e:
                print(f"[QueryRewriter] LLM 加载失败: {e}")

        return self._llm

    # ============================================
    # 1. 关键词提取（规则改写）
    # ============================================

    def _extract_keywords(self, query: str) -> List[str]:
        """使用 jieba 提取关键词"""
        try:
            import jieba.analyse
            keywords = jieba.analyse.extract_tags(
                query,
                topK=10,
                withWeight=False,
                allowPOS=(
                    "n", "nr", "ns", "nt", "nz", "v", "vn", "vg",
                    "a", "an", "i", "l", "g", "j",
                ),
            )
            return [k.lower() for k in keywords if k.strip()]
        except Exception:
            # 回退到简单分词
            tokens = re.findall(r"[\u4e00-\u9fa5]{2,}|[a-zA-Z]+", query.lower())
            return [t for t in tokens if t not in QUERY_STOP_WORDS]

    # ============================================
    # 2. 同义词扩展（规则改写）
    # ============================================

    def _expand_synonyms(self, keywords: List[str]) -> List[str]:
        """基于同义词表扩展关键词"""
        expanded = list(keywords)
        for kw in keywords:
            if kw in SYNONYMS:
                for syn in SYNONYMS[kw]:
                    if syn not in expanded:
                        expanded.append(syn)
        return expanded

    # ============================================
    # 3. 规则改写（LLM 不可用时的回退）
    # ============================================

    def _rule_rewrite(self, query: str) -> Dict:
        """规则改写：关键词提取 + 同义词扩展"""
        # 提取关键词
        keywords = self._extract_keywords(query)

        # 同义词扩展
        expanded_keywords = self._expand_synonyms(keywords)

        # 生成扩展查询（拼接关键词）
        expanded_query = " ".join(expanded_keywords) if expanded_keywords else query

        return {
            "original": query,
            "keywords": keywords,
            "expanded_keywords": expanded_keywords,
            "expanded_query": expanded_query,
            "rewrites": [expanded_query] if expanded_query != query else [],
            "method": "rule",
        }

    # ============================================
    # 4. LLM 查询扩展
    # ============================================

    async def _llm_rewrite(self, query: str) -> Dict:
        """使用 LLM 进行查询扩展"""
        llm = self._get_llm()
        if llm is None:
            return self._rule_rewrite(query)

        try:
            # 构造扩展 prompt
            prompt = (
                f"请将以下用户查询改写为 3 个不同的检索友好的表达形式，用于知识库检索。\n\n"
                f"要求：\n"
                f"1. 保留核心意图\n"
                f"2. 使用不同的表达方式（同义词替换、句式变换）\n"
                f"3. 每个改写独立成行\n"
                f"4. 不要编号，不要解释\n\n"
                f"用户查询：{query}\n\n"
                f"改写结果："
            )

            # 收集 LLM 输出
            result_text = ""
            async for token in llm.chat_stream(
                question=prompt,
                system_prompt="你是一个查询改写助手，只输出改写后的查询，每行一个，不要其他内容。",
            ):
                result_text += token

            # 如果 LLM 返回为空或明显错误（含错误标识），降级到规则改写
            if not result_text.strip() or any(
                err_marker in result_text for err_marker in
                ["Error code:", "[错误]", "Authentication Fails", "invalid_request_error"]
            ):
                print(f"[QueryRewriter] LLM 返回异常，降级到规则改写: {result_text[:200]}")
                return self._rule_rewrite(query)

            # 解析改写结果（按行分割）
            rewrites = []
            for line in result_text.strip().split("\n"):
                line = line.strip()
                # 移除可能的编号
                line = re.sub(r"^[\d]+[.、)\s]+", "", line)
                # 过滤：太短、含错误标识、与原查询相同
                if not line or len(line) < 2:
                    continue
                if line == query:
                    continue
                # 过滤含错误信息的行
                if any(err in line for err in ["Error", "error", "错误", "失败", "invalid", "Authentication"]):
                    continue
                rewrites.append(line)

            # 限制最多 3 个
            rewrites = rewrites[:3]

            # 如果 LLM 没生成有效改写，降级到规则改写
            if not rewrites:
                print("[QueryRewriter] LLM 未生成有效改写，降级到规则改写")
                return self._rule_rewrite(query)

            # 同时提取关键词（规则方式）
            keywords = self._extract_keywords(query)

            return {
                "original": query,
                "keywords": keywords,
                "expanded_keywords": self._expand_synonyms(keywords),
                "expanded_query": " ".join(keywords),
                "rewrites": rewrites,
                "method": "llm",
            }

        except Exception as e:
            print(f"[QueryRewriter] LLM 改写失败，回退到规则: {e}")
            return self._rule_rewrite(query)

    # ============================================
    # 5. 对外接口
    # ============================================

    async def rewrite(self, query: str) -> Dict:
        """
        查询改写主入口
        Returns: {
            "original": 原始查询,
            "keywords": 关键词列表,
            "expanded_keywords": 扩展后的关键词,
            "expanded_query": 扩展查询（用于 BM25）,
            "rewrites": 改写后的查询列表（用于多路召回）,
            "method": 改写方法 (llm/rule)
        }
        """
        # 检查缓存
        cached = self.cache.get(query, "rewrite")
        if cached is not None:
            return cached

        # 改写
        result = await self._llm_rewrite(query)

        # 写入缓存
        self.cache.set(query, result, "rewrite")

        return result

    def rewrite_sync(self, query: str) -> Dict:
        """同步改写（仅规则模式，不调用 LLM）"""
        cached = self.cache.get(query, "rewrite_sync")
        if cached is not None:
            return cached

        result = self._rule_rewrite(query)
        self.cache.set(query, result, "rewrite_sync")
        return result

    def get_all_queries(self, rewrite_result: Dict) -> List[str]:
        """
        从改写结果中提取所有查询（原始 + 改写 + 扩展）
        用于多路召回
        """
        queries = [rewrite_result["original"]]
        if rewrite_result.get("rewrites"):
            queries.extend(rewrite_result["rewrites"])
        if rewrite_result.get("expanded_query") and rewrite_result["expanded_query"] != rewrite_result["original"]:
            queries.append(rewrite_result["expanded_query"])
        return queries


# 全局单例
_query_rewriter: QueryRewriter | None = None


def get_query_rewriter() -> QueryRewriter:
    """获取查询改写服务单例"""
    global _query_rewriter
    if _query_rewriter is None:
        _query_rewriter = QueryRewriter()
    return _query_rewriter
