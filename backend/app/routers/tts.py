"""
TTS 路由：/api/tts
文本转语音接口，对接 GPT-SoVITS
"""
import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend.app.services.tts import get_tts_service

router = APIRouter(prefix="/api/tts", tags=["语音合成"])


class TTSRequest(BaseModel):
    text: str
    text_language: str = "zh"
    refer_wav_path: str = ""
    prompt_text: str = ""
    prompt_language: str = "zh"


@router.post("")
async def text_to_speech(request: TTSRequest):
    """
    文本转语音接口
    返回 WAV 格式音频流
    """
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="合成文本不能为空")

    # 检查 GPT-SoVITS 服务是否可用
    tts = get_tts_service()
    if not tts.is_ready():
        raise HTTPException(
            status_code=503,
            detail="GPT-SoVITS 服务未启动，请检查服务是否运行在 " + tts.api_url,
        )

    async def generate_audio():
        async for chunk in tts.synthesize(
            text=text,
            text_language=request.text_language,
            refer_wav_path=request.refer_wav_path,
            prompt_text=request.prompt_text,
            prompt_language=request.prompt_language,
        ):
            yield chunk

    return StreamingResponse(
        generate_audio(),
        media_type="audio/wav",
        headers={
            "Content-Disposition": "attachment; filename=speech.wav",
            "X-Generated-Text": text[:50],  # 调试信息
        },
    )


@router.get("/status")
async def tts_status():
    """TTS 服务状态检查"""
    tts = get_tts_service()
    return {
        "available": tts.is_ready(),
        "api_url": tts.api_url,
        "default_refer_wav": tts.default_refer_wav,
    }
