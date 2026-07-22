"""
数字人口播系统 - FastAPI 后端入口
第1周：Live2D 渲染 + 口型同步（前端独立完成）
第2周：RAG 知识库 + DeepSeek LLM 集成
第3周：GPT-SoVITS TTS 声音克隆集成
"""
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# 加载 .env 环境变量（override=True 强制覆盖系统环境变量，确保项目配置优先）
load_dotenv(override=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时加载资源，关闭时清理"""
    print("[后端] 数字人口播系统启动中...")
    print(f"[后端] DeepSeek API Key: {'已配置' if os.getenv('DEEPSEEK_API_KEY', '').startswith('sk-') else '未配置（如需LLM请配置）'}")

    # 初始化知识库（自动加载文档）
    try:
        from backend.app.services.knowledge_base import get_knowledge_base_service
        kb = get_knowledge_base_service()
        count = kb.index_documents()
        stats = kb.get_stats()
        print(f"[后端] 知识库已就绪: {count} 个片段, {stats['total_documents']} 篇文档")
        print(f"[后端] Embedding: {'可用' if stats['embedding_available'] else '降级模式'}, BM25: {'可用' if stats['bm25_available'] else '不可用'}")

        # 启动 Reranker 后台异步加载（不阻塞启动，加载完成后自动生效）
        if kb.enable_rerank:
            kb.reranker.start_background_load()
            print(f"[后端] Reranker 后台加载中（不阻塞启动），模型: {kb.reranker.model_name}")
    except Exception as e:
        print(f"[后端] 知识库初始化警告: {e}")

    # 检查 TTS 服务
    try:
        from backend.app.services.tts import get_tts_service
        tts = get_tts_service()
        tts_status = "已就绪" if tts.is_ready() else "未启动 (GPT-SoVITS 需在 127.0.0.1:9880)"
        print(f"[后端] TTS 服务: {tts_status}")
    except Exception as e:
        print(f"[后端] TTS 检查失败: {e}")

    yield
    print("[后端] 服务关闭")


app = FastAPI(
    title="数字人口播系统 API",
    description="动漫数字人口播 + 企业RAG问答 + GPT-SoVITS TTS",
    version="0.3.0",
    lifespan=lifespan,
)

# CORS 跨域配置（允许前端 Vite 开发服务器访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
from backend.app.routers import chat, tts, documents

app.include_router(chat.router)
app.include_router(tts.router)
app.include_router(documents.router)


@app.get("/api/health")
async def health_check():
    """健康检查接口"""
    from backend.app.services.tts import get_tts_service
    tts_ready = get_tts_service().is_ready()
    return {
        "status": "ok",
        "service": "digital-human-backend",
        "week": 3,
        "features": {
            "live2d_render": True,
            "lip_sync": True,
            "rag_qa": True,
            "tts": tts_ready,
        },
    }


@app.get("/api/info")
async def project_info():
    """项目信息接口"""
    from backend.app.services.tts import get_tts_service
    tts_ready = get_tts_service().is_ready()
    return {
        "project": "动漫数字人口播 + 企业RAG问答 + GPT-SoVITS TTS",
        "current_week": 3,
        "features": {
            "live2d_render": True,
            "lip_sync": True,
            "rag_qa": True,
            "tts": tts_ready,
        },
        "next_features": ["全链路端到端联调"],
    }


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("BACKEND_HOST", "0.0.0.0")
    port = int(os.getenv("BACKEND_PORT", "8000"))
    print(f"[后端] 启动地址: http://{host}:{port}")
    uvicorn.run("backend.app.main:app", host=host, port=port, reload=True)
