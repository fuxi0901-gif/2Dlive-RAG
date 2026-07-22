"""
聊天问答路由：/api/chat
整合 RAG 增强检索 + LLM 流式生成 + 引用溯源
对标国内大厂知识库问答产品
"""
import os
import re
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend.app.services.knowledge_base import get_knowledge_base_service
from backend.app.services.llm import get_llm_service

router = APIRouter(prefix="/api/chat", tags=["聊天问答"])


# ============================================
# 闲聊检测：判断用户输入是否需要查知识库
# ============================================
# 闲聊模式：问候、感谢、告别、简单确认、表情等 → 直接走 LLM，跳过 RAG
# 问题模式：包含疑问词、专业术语、具体需求 → 走 RAG 检索

# 闲聊关键词（精确匹配，不分词）
CASUAL_PATTERNS = {
    # 问候
    "你好", "您好", "hi", "hello", "hey", "嗨", "早上好", "下午好",
    "晚上好", "早", "在吗", "在不在",
    # 感谢
    "谢谢", "感谢", "thanks", "thank you", "多谢", "辛苦了", "谢了",
    # 告别
    "再见", "拜拜", "bye", "goodbye", "晚安", "回头见", "下次见",
    # 简单确认/回应
    "好的", "嗯", "ok", "okay", "收到", "了解", "明白", "知道",
    "是的", "对的", "没错", "嗯嗯", "好的呀", "好呀",
    # 其他闲聊
    "你是谁", "你叫什么", "你是什么", "介绍一下你自己", "你能做什么",
    "你会什么", "你的功能", "你是ai吗", "你是机器人吗",
}


def is_smalltalk(text: str) -> bool:
    """
    判断用户输入是否为闲聊（不需要查知识库）
    规则：
    1. 文本很短（<=8字）且匹配闲聊关键词
    2. 纯问候/感谢/告别类
    3. 不包含疑问词（什么/怎么/为什么/哪/如何/？/吗/呢）
    """
    text = text.strip().lower()

    # 空文本不算闲聊（走 400 错误）
    if not text:
        return False

    # 包含问号，大概率是问题
    if "?" in text or "？" in text:
        return False

    # 包含疑问词，大概率是问题
    question_words = ["什么", "怎么", "为什么", "如何", "哪里", "哪儿",
                      "哪个", "哪些", "多少", "为什么", "吗", "呢", "谁"]
    for w in question_words:
        if w in text:
            return False

    # 精确匹配闲聊关键词
    if text in CASUAL_PATTERNS:
        return True

    # 短文本（<=8字）且包含问候/感谢/告别词
    if len(text) <= 12:
        casual_keywords = ["你好", "您好", "谢谢", "感谢", "再见", "拜拜",
                          "晚安", "早上好", "下午好", "晚上好", "辛苦"]
        for kw in casual_keywords:
            if kw in text:
                return True

    return False


class ChatRequest(BaseModel):
    question: str
    stream: bool = True
    top_k: int = int(os.getenv("RETRIEVE_TOP_K", "5"))
    use_enhanced: bool = True  # 是否使用增强检索（查询改写+重排）


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    citations: list[dict] = []
    rewrite_info: dict = None
    rerank_used: bool = False


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    非流式问答接口
    前端 POST {question: "问题内容"} 返回完整回答 + 引用溯源
    闲聊（问候/感谢/告别）直接走 LLM，不查知识库
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    llm = get_llm_service()

    # ===== 闲聊短路：不查知识库，直接 LLM 对话 =====
    if is_smalltalk(question):
        print(f"[Chat] 闲聊模式（跳过 RAG）: {question}")
        if not llm.is_ready():
            return ChatResponse(
                answer="[系统提示] DeepSeek API Key 未配置，请先配置 API Key。",
                sources=[], citations=[], rewrite_info=None, rerank_used=False,
            )
        answer_parts = []
        async for token in llm.chat_stream(question, context=""):
            answer_parts.append(token)
        return ChatResponse(
            answer="".join(answer_parts),
            sources=[], citations=[], rewrite_info=None, rerank_used=False,
        )

    # ===== RAG 模式：检索知识库 =====
    kb = get_knowledge_base_service()

    # 1. RAG 检索（增强版：查询改写 + 多路召回 + RRF + 重排）
    if request.use_enhanced:
        retrieval_result = await kb.query_enhanced(question, top_k=request.top_k)
        docs = retrieval_result["results"]
        rewrite_info = retrieval_result["rewrite_info"]
        rerank_used = retrieval_result["rerank_used"]
    else:
        docs = kb.query(question, top_k=request.top_k)
        rewrite_info = None
        rerank_used = False

    # 2. 构建上下文（优先使用父切片内容，提供更大上下文）
    context_parts = []
    citations = []
    for i, doc in enumerate(docs, 1):
        # 优先用父切片内容（如果存在），提供更完整的上下文
        context_content = doc.get("parent_content") or doc["content"]
        source = doc.get("source", "")
        page = doc.get("page", 1)
        section = doc.get("section", "")

        context_parts.append(
            f"[来源 {i}] {source}"
            f"{f' 第{page}页' if page > 1 else ''}"
            f"{f' / {section}' if section else ''}:\n{context_content}"
        )

        # 构建引用信息
        citations.append({
            "index": i,
            "source": source,
            "page": page,
            "section": section,
            "chunk_type": doc.get("chunk_type", "text"),
            "preview": doc.get("content", "")[:150].replace("\n", " ").strip() + "...",
            "score": doc.get("score", 0),
            "rerank_score": doc.get("rerank_score"),
            "has_parent_context": bool(doc.get("parent_content")),
            "retriever": doc.get("retriever", ""),
        })

    context = "\n\n".join(context_parts)

    # 3. LLM 生成
    if not llm.is_ready():
        return ChatResponse(
            answer="[系统提示] DeepSeek API Key 未配置，请先配置 API Key。",
            sources=[],
            citations=citations,
            rewrite_info=rewrite_info,
            rerank_used=rerank_used,
        )

    answer_parts = []
    async for token in llm.chat_stream(question, context=context):
        answer_parts.append(token)

    return ChatResponse(
        answer="".join(answer_parts),
        sources=list(set(d["source"] for d in docs)),
        citations=citations,
        rewrite_info=rewrite_info,
        rerank_used=rerank_used,
    )


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """
    流式问答接口（SSE）
    前端通过 EventSource 接收逐字输出 + 引用溯源信息
    闲聊（问候/感谢/告别）直接走 LLM，不查知识库
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    llm = get_llm_service()

    # ===== 闲聊短路：不查知识库，直接 LLM 对话 =====
    if is_smalltalk(question):
        print(f"[Chat] 闲聊模式（跳过 RAG）: {question}")

        async def generate_casual():
            # 闲聊模式：无检索结果，直接流式输出
            meta = {
                "type": "sources",
                "sources": [],
                "citations": [],
                "rewrite_info": None,
                "rerank_used": False,
                "retrieval_count": 0,
                "mode": "casual",
            }
            yield f"data: {json.dumps(meta, ensure_ascii=False)}\n\n"

            if not llm.is_ready():
                yield f"data: {json.dumps({'type': 'error', 'message': 'DeepSeek API Key 未配置'}, ensure_ascii=False)}\n\n"
                return

            answer = ""
            async for token in llm.chat_stream(question, context=""):
                answer += token
                yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

            yield f"data: {json.dumps({'type': 'done', 'answer': answer, 'sources': [], 'citations': [], 'mode': 'casual'}, ensure_ascii=False)}\n\n"

        return StreamingResponse(generate_casual(), media_type="text/event-stream")

    # ===== RAG 模式：检索知识库 =====
    kb = get_knowledge_base_service()

    # 1. RAG 检索（增强版）
    if request.use_enhanced:
        retrieval_result = await kb.query_enhanced(question, top_k=request.top_k)
        docs = retrieval_result["results"]
        rewrite_info = retrieval_result["rewrite_info"]
        rerank_used = retrieval_result["rerank_used"]
    else:
        docs = kb.query(question, top_k=request.top_k)
        rewrite_info = None
        rerank_used = False

    # 2. 构建上下文
    context_parts = []
    citations = []
    sources = []
    for i, doc in enumerate(docs, 1):
        context_content = doc.get("parent_content") or doc["content"]
        source = doc.get("source", "")
        page = doc.get("page", 1)
        section = doc.get("section", "")

        context_parts.append(
            f"[来源 {i}] {source}"
            f"{f' 第{page}页' if page > 1 else ''}"
            f"{f' / {section}' if section else ''}:\n{context_content}"
        )

        citations.append({
            "index": i,
            "source": source,
            "page": page,
            "section": section,
            "chunk_type": doc.get("chunk_type", "text"),
            "preview": doc.get("content", "")[:150].replace("\n", " ").strip() + "...",
            "score": doc.get("score", 0),
            "rerank_score": doc.get("rerank_score"),
            "has_parent_context": bool(doc.get("parent_content")),
            "retriever": doc.get("retriever", ""),
        })

        if source and source not in sources:
            sources.append(source)

    context = "\n\n".join(context_parts)

    # 3. LLM 流式生成
    async def generate():
        # 先发送检索信息（来源 + 引用 + 改写信息）
        meta = {
            "type": "sources",
            "sources": sources,
            "citations": citations,
            "rewrite_info": rewrite_info,
            "rerank_used": rerank_used,
            "retrieval_count": len(docs),
            "mode": "rag",
        }
        yield f"data: {json.dumps(meta, ensure_ascii=False)}\n\n"

        if not llm.is_ready():
            yield f"data: {json.dumps({'type': 'error', 'message': 'DeepSeek API Key 未配置'}, ensure_ascii=False)}\n\n"
            return

        answer = ""
        async for token in llm.chat_stream(question, context=context):
            answer += token
            yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

        # 发送结束标记（含完整答案 + 引用）
        done_payload = {
            "type": "done",
            "answer": answer,
            "sources": sources,
            "citations": citations,
            "rewrite_info": rewrite_info,
            "rerank_used": rerank_used,
            "mode": "rag",
        }
        yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
    )
