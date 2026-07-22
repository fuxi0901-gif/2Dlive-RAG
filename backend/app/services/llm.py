"""
LLM 服务：封装 DeepSeek API 流式调用
"""
import os
from typing import AsyncIterator

from openai import AsyncOpenAI


class LLMService:
    """大语言模型服务（DeepSeek）"""

    def __init__(self):
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        self.base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        self.model = os.getenv("LLM_MODEL", "deepseek-chat").strip()

        if not self.api_key or not self.api_key.startswith("sk-"):
            print("[LLM] 警告: DEEPSEEK_API_KEY 未配置或格式不正确")
            self.client = None
        else:
            self.client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )

    def is_ready(self) -> bool:
        """检查 LLM 是否已配置"""
        return self.client is not None

    # 闲聊模式 system prompt（不查知识库时使用）
    CASUAL_SYSTEM_PROMPT = (
        "你是一位友善的数字人助手。"
        "用户正在和你闲聊，请自然、亲切地回应。"
        "回答要简洁、口语化，像朋友聊天一样。"
    )

    # RAG 模式 system prompt（查知识库时使用）
    RAG_SYSTEM_PROMPT = (
        "你是一位专业的企业数字人客服助手。"
        "请基于提供的企业知识库信息回答用户问题。"
        "如果知识库中没有相关信息，请诚实告知用户，不要编造答案。"
        "回答要简洁、专业、有礼貌。"
    )

    async def chat_stream(
        self,
        question: str,
        context: str = "",
        system_prompt: str = "",
    ) -> AsyncIterator[str]:
        """
        流式对话：将检索到的上下文作为背景知识，生成回答
        Yields: 逐字输出的回答内容
        """
        if not self.is_ready():
            yield "[错误] DeepSeek API Key 未配置。请在 .env 文件中设置 DEEPSEEK_API_KEY。"
            return

        # 构建 system prompt（无 context 时用闲聊模式，有 context 时用 RAG 模式）
        if not system_prompt:
            system_prompt = self.RAG_SYSTEM_PROMPT if context else self.CASUAL_SYSTEM_PROMPT

        # 构建消息
        messages = [
            {"role": "system", "content": system_prompt},
        ]

        if context:
            messages.append({
                "role": "system",
                "content": f"以下是从企业知识库检索到的相关信息：\n\n{context}\n\n请基于以上信息回答用户问题。",
            })

        messages.append({"role": "user", "content": question})

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                temperature=0.7,
                max_tokens=1024,
            )

            async for chunk in response:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content

        except Exception as e:
            print(f"[LLM] API 调用错误: {e}")
            yield f"[错误] LLM 调用失败: {str(e)}"


# 全局单例
_llm_service: LLMService | None = None


def get_llm_service() -> LLMService:
    """获取 LLM 服务单例"""
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
