"""
TTS 服务：封装 GPT-SoVITS / IndexTTS-2 API 调用
支持声音克隆和文本转语音
"""
import os
import ssl
from typing import AsyncIterator

import httpx

# 禁用 SSL 验证（访问 BitaHub 自签名 HTTPS 证书）
ssl._create_default_https_context = ssl._create_unverified_context
import urllib.request


class TTSService:
    """文本转语音服务（GPT-SoVITS / IndexTTS-2）"""

    def __init__(self):
        self.api_url = os.getenv("GPT_SOVITS_API_URL", "http://127.0.0.1:9880").rstrip("/")
        self.timeout = 60.0  # TTS 合成可能需要较长时间
        # 是否使用 HTTPS（云端服务需要禁用 SSL 验证）
        self.is_https = self.api_url.startswith("https://")

        # 默认参考音频配置（用于声音克隆）
        self.default_refer_wav = os.getenv("TTS_REFER_WAV", "")
        self.default_prompt_text = os.getenv("TTS_PROMPT_TEXT", "")
        self.default_prompt_language = os.getenv("TTS_PROMPT_LANGUAGE", "zh")

    def is_ready(self) -> bool:
        """检查 TTS 服务是否可用"""
        try:
            import urllib.request
            # 用 GET 方法请求 /health（更通用）
            url = f"{self.api_url}/health"
            req = urllib.request.Request(
                url,
                method="GET",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            # HTTPS 需要禁用 SSL 验证
            if self.is_https:
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                with urllib.request.urlopen(req, timeout=5, context=ctx) as resp:
                    return resp.status == 200
            else:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status == 200
        except Exception as e:
            print(f"[TTS] 健康检查失败: {e}")
            return False

    async def synthesize(
        self,
        text: str,
        text_language: str = "zh",
        refer_wav_path: str = "",
        prompt_text: str = "",
        prompt_language: str = "zh",
    ) -> AsyncIterator[bytes]:
        """
        调用 TTS API 合成语音
        返回音频数据流（WAV 格式）
        """
        # 使用默认参考音频
        if not refer_wav_path and self.default_refer_wav:
            refer_wav_path = self.default_refer_wav
        if not prompt_text and self.default_prompt_text:
            prompt_text = self.default_prompt_text
        if not prompt_language and self.default_prompt_language:
            prompt_language = self.default_prompt_language

        payload = {
            "text": text,
            "text_language": text_language,
        }

        # 如果有参考音频，添加声音克隆参数
        if refer_wav_path:
            payload["refer_wav_path"] = refer_wav_path
            payload["prompt_text"] = prompt_text
            payload["prompt_language"] = prompt_language

        # HTTPS 禁用 SSL 验证
        client_kwargs = {"timeout": self.timeout}
        if self.is_https:
            client_kwargs["verify"] = False

        async with httpx.AsyncClient(**client_kwargs) as client:
            async with client.stream(
                "POST",
                f"{self.api_url}/",
                json=payload,
                headers={"Content-Type": "application/json"},
            ) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    yield chunk

    async def synthesize_simple(self, text: str) -> bytes:
        """
        简化版 TTS 合成，返回完整音频数据
        """
        chunks = []
        async for chunk in self.synthesize(text):
            chunks.append(chunk)
        return b"".join(chunks)


# 全局单例
_tts_service: TTSService | None = None


def get_tts_service() -> TTSService:
    """获取 TTS 服务单例"""
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService()
    return _tts_service
