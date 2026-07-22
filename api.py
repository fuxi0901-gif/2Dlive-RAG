"""
IndexTTS-2 FastAPI 包装器
====================================
兼容 GPT-SoVITS 的 API 接口格式（端口 9880）
让本地后端 tts.py 无需任何改动即可调用 IndexTTS-2

启动方式:
    uv run api.py --host 0.0.0.0 --port 9880
    或
    python api.py --host 0.0.0.0 --port 9880

API 端点:
    POST /tts         - 同步合成 (兼容 GPT-SoVITS 格式)
    POST /tts_stream  - 流式合成 (SSE)
    GET  /docs        - API 文档
    GET  /health      - 健康检查
"""
import os
import sys
import time
import uuid
import argparse
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# 添加当前目录到 sys.path (与 webui.py 保持一致)
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, "indextts"))

# ============================================================
# FastAPI 与依赖
# ============================================================
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional
import uvicorn

# ============================================================
# IndexTTS-2 模型加载
# ============================================================
print("[API] 正在加载 IndexTTS-2 模型... (首次加载约 30-60 秒)")
t0 = time.time()

from indextts.infer_v2 import IndexTTS2

# 全局模型实例 (启动时加载一次)
_tts_model: Optional[IndexTTS2] = None
_model_loading = False
_model_error: Optional[str] = None


def get_model() -> IndexTTS2:
    """获取模型实例 (懒加载)"""
    global _tts_model, _model_loading, _model_error
    if _tts_model is not None:
        return _tts_model
    if _model_loading:
        raise HTTPException(status_code=503, detail="模型正在加载中，请稍后重试")
    if _model_error:
        raise HTTPException(status_code=500, detail=f"模型加载失败: {_model_error}")

    _model_loading = True
    try:
        model = IndexTTS2(
            cfg_path="checkpoints/config.yaml",
            model_dir="checkpoints",
            use_fp16=True,         # FP16 推理 (速度更快, 显存更省)
            use_deepspeed=False,
            use_accel=False,
            use_torch_compile=False,
        )
        _tts_model = model
        print(f"[API] IndexTTS-2 模型加载完成, 耗时 {time.time()-t0:.1f}s")
        return model
    except Exception as e:
        _model_error = str(e)
        print(f"[API] 模型加载失败: {e}")
        raise HTTPException(status_code=500, detail=f"模型加载失败: {e}")
    finally:
        _model_loading = False


# ============================================================
# 默认参考音频配置 (从环境变量读取)
# ============================================================
DEFAULT_REF_AUDIO = os.getenv("TTS_REFER_WAV", "./参考音频/参考音频_10s.wav")
DEFAULT_REF_TEXT = os.getenv("TTS_PROMPT_TEXT", "天行健君子以自强不息记住君子，不。")
DEFAULT_REF_LANG = os.getenv("TTS_PROMPT_LANGUAGE", "zh")

# 临时音频输出目录
OUTPUT_DIR = tempfile.mkdtemp(prefix="indextts_api_")
print(f"[API] 音频输出目录: {OUTPUT_DIR}")


# ============================================================
# FastAPI 应用
# ============================================================
app = FastAPI(
    title="IndexTTS-2 API",
    description="B站开源 IndexTTS-2 零样本声音克隆 TTS 服务 (兼容 GPT-SoVITS API)",
    version="2.0.0",
)


# ============================================================
# 数据模型
# ============================================================
class TTSRequest(BaseModel):
    """TTS 合成请求 (兼容 GPT-SoVITS 格式)"""
    text: str                                    # 要合成的文本
    text_lang: str = "zh"                        # 文本语言
    ref_audio_path: Optional[str] = None         # 参考音频路径 (None 用默认)
    prompt_lang: str = "zh"                      # 参考音频语言
    prompt_text: Optional[str] = None            # 参考音频文字 (None 用默认)
    speed_factor: float = 1.0                    # 语速
    text_split_method: str = "cut5"              # 文本切分方法
    batch_size: int = 1                          # 批量大小
    media_type: str = "wav"                      # 输出格式
    streaming_mode: bool = False                 # 流式模式


# ============================================================
# 健康检查
# ============================================================
@app.get("/health")
async def health():
    """健康检查"""
    return {
        "status": "ok",
        "model": "IndexTTS-2",
        "model_loaded": _tts_model is not None,
        "model_loading": _model_loading,
        "model_error": _model_error,
        "default_ref_audio": DEFAULT_REF_AUDIO,
        "default_ref_audio_exists": os.path.exists(DEFAULT_REF_AUDIO),
        "gpu_available": _check_gpu(),
    }


def _check_gpu() -> bool:
    """检查 GPU 是否可用"""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# ============================================================
# 兼容 GPT-SoVITS 的 /tts 端点
# ============================================================
@app.post("/tts")
async def tts(req: TTSRequest):
    """
    文本转语音 (兼容 GPT-SoVITS API 格式)

    本地后端 tts.py 调用方式:
        POST http://<host>:9880/tts
        Body: {"text": "你好世界", "text_lang": "zh", "ref_audio_path": "...", "prompt_text": "..."}
    """
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text 不能为空")

    # 获取模型
    model = get_model()

    # 参考音频
    ref_audio = req.ref_audio_path or DEFAULT_REF_AUDIO
    if not os.path.exists(ref_audio):
        raise HTTPException(
            status_code=400,
            detail=f"参考音频不存在: {ref_audio}"
        )

    # 输出文件
    output_file = os.path.join(OUTPUT_DIR, f"{uuid.uuid4().hex}.wav")

    try:
        print(f"[API] TTS 合成: text={req.text[:50]}... ref={ref_audio}")
        t_start = time.time()

        # 调用 IndexTTS-2 推理
        # infer(spk_audio_prompt, text, output_path, ...)
        model.infer(
            spk_audio_prompt=ref_audio,
            text=req.text,
            output_path=output_file,
            verbose=False,
        )

        elapsed = time.time() - t_start
        file_size = os.path.getsize(output_file) if os.path.exists(output_file) else 0
        print(f"[API] 合成完成: 耗时 {elapsed:.2f}s, 文件 {file_size} bytes")

        if not os.path.exists(output_file):
            raise HTTPException(status_code=500, detail="合成失败: 输出文件未生成")

        # 返回音频文件
        return FileResponse(
            path=output_file,
            media_type="audio/wav",
            filename=f"tts_{int(time.time())}.wav",
            headers={
                "X-Synthesis-Time": f"{elapsed:.2f}",
                "X-File-Size": str(file_size),
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"[API] TTS 失败: {e}")
        raise HTTPException(status_code=500, detail=f"TTS 合成失败: {e}")


# ============================================================
# 兼容 GPT-SoVITS 原生 / 端点
# ============================================================
@app.post("/")
@app.api_route("/", methods=["POST", "GET"])
async def gpt_sovits_compat_root(request_data: dict = None):
    """
    兼容 GPT-SoVITS 原生 API 格式
    本地后端 tts.py 默认调用 POST /

    支持的字段映射:
        text             -> text
        text_language    -> text_lang
        refer_wav_path   -> ref_audio_path
        prompt_text      -> prompt_text
        prompt_language  -> prompt_lang
    """
    if request_data is None:
        request_data = {}

    # 字段映射 (GPT-SoVITS 格式 -> IndexTTS-2 格式)
    mapped = {
        "text": request_data.get("text", ""),
        "text_lang": request_data.get("text_language", request_data.get("text_lang", "zh")),
        "ref_audio_path": request_data.get("refer_wav_path", request_data.get("ref_audio_path")),
        "prompt_text": request_data.get("prompt_text"),
        "prompt_lang": request_data.get("prompt_language", request_data.get("prompt_lang", "zh")),
    }

    if not mapped["text"].strip():
        raise HTTPException(status_code=400, detail="text 不能为空")

    # 复用 tts() 逻辑
    req = TTSRequest(**mapped)
    return await tts(req)


# ============================================================
# 简化版 GET 端点 (方便测试)
# ============================================================
@app.get("/tts_simple")
async def tts_simple(
    text: str = Query(..., description="要合成的文本"),
    ref_audio: Optional[str] = Query(None, description="参考音频路径"),
):
    """简化版 TTS (GET 方法, 方便浏览器测试)"""
    req = TTSRequest(text=text, ref_audio_path=ref_audio)
    return await tts(req)


# ============================================================
# 根路径
# ============================================================
@app.get("/")
async def root():
    """根路径 - 返回 API 信息"""
    return {
        "name": "IndexTTS-2 API",
        "version": "2.0.0",
        "description": "B站开源 IndexTTS-2 零样本声音克隆 TTS 服务",
        "endpoints": {
            "POST /tts": "文本转语音 (兼容 GPT-SoVITS)",
            "GET /tts_simple": "简化版 TTS (GET, 测试用)",
            "GET /health": "健康检查",
            "GET /docs": "API 文档 (Swagger UI)",
        },
        "default_ref_audio": DEFAULT_REF_AUDIO,
        "default_ref_text": DEFAULT_REF_TEXT,
    }


# ============================================================
# 启动
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="IndexTTS-2 API 服务")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=9880, help="监听端口")
    parser.add_argument("--preload", action="store_true", help="启动时预加载模型")
    args = parser.parse_args()

    print("=" * 60)
    print("IndexTTS-2 API 服务")
    print("=" * 60)
    print(f"  监听地址: {args.host}:{args.port}")
    print(f"  参考音频: {DEFAULT_REF_AUDIO}")
    print(f"  参考文字: {DEFAULT_REF_TEXT}")
    print(f"  API 文档: http://{args.host}:{args.port}/docs")
    print("=" * 60)

    # 预加载模型 (推荐)
    if args.preload:
        print("[API] 预加载模型中...")
        try:
            get_model()
        except Exception as e:
            print(f"[API] 预加载失败: {e}")
            print("[API] 将在首次请求时加载模型")

    # 启动服务
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
