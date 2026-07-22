"""
文档管理路由：/api/documents
对标国内大厂知识库产品的文档管理能力
功能：
    - POST /upload: 上传文档（支持多文件，SHA256 去重）
    - GET /list: 列出所有文档
    - GET /stats: 知识库统计（含重排/查询改写状态）
    - GET /{doc_id}: 获取文档详情
    - GET /{doc_id}/chunks: 获取文档切片预览
    - DELETE /{doc_id}: 删除文档
    - POST /rebuild: 重建索引
    - POST /search: 测试检索（增强版，含查询改写+重排）
    - POST /search/enhanced: 增强检索（完整管线）
    - GET /supported-formats: 获取支持的格式列表
    - GET /check-duplicate: 检查文件是否重复（基于哈希）
"""
import os
import shutil
import tempfile
from pathlib import Path
from typing import List

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.app.services.knowledge_base import get_knowledge_base_service
from backend.app.services.document_parser import SUPPORTED_EXTENSIONS, MAX_FILE_SIZE

router = APIRouter(prefix="/api/documents", tags=["文档管理"])

# 支持的文件扩展名列表
SUPPORTED_EXT_LIST = list(SUPPORTED_EXTENSIONS.keys())


# ============================================
# 数据模型
# ============================================

class DocumentUploadResponse(BaseModel):
    """文档上传响应"""
    doc_id: str
    file_name: str
    file_size: int
    chunk_count: int
    char_count: int
    token_count: int = 0
    index_time: float
    file_hash: str = ""
    duplicate: bool = False
    message: str = "上传成功"


class RebuildRequest(BaseModel):
    """重建索引请求"""
    force: bool = False


class SearchRequest(BaseModel):
    """检索测试请求"""
    question: str
    top_k: int = 5


class EnhancedSearchRequest(BaseModel):
    """增强检索请求"""
    question: str
    top_k: int = 5


# ============================================
# 路由
# ============================================

@router.get("/supported-formats")
async def get_supported_formats():
    """获取支持的文件格式列表"""
    formats = {
        "文档类": [".pdf", ".docx", ".doc", ".md", ".markdown", ".txt", ".log", ".rtf", ".epub"],
        "表格类": [".xlsx", ".xls", ".csv"],
        "演示文稿": [".pptx", ".ppt"],
        "网页/数据": [".html", ".htm", ".json", ".xml"],
        "邮件": [".eml"],
        "图片(OCR)": [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"],
    }
    return {
        "supported_formats": SUPPORTED_EXT_LIST,
        "categories": formats,
        "max_file_size_mb": MAX_FILE_SIZE / 1024 / 1024,
    }


@router.post("/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    skip_duplicate: bool = Query(False, description="跳过重复文件检查"),
):
    """
    上传文档到知识库（支持多文件同时上传）
    自动：SHA256 去重 → 解析 → 切片 → 向量化 → 入库
    """
    if not files:
        raise HTTPException(status_code=400, detail="未提供文件")

    kb = get_knowledge_base_service()
    results = []
    errors = []
    duplicates = []

    # 确保文档目录存在
    doc_dir = Path(kb.doc_dir)
    doc_dir.mkdir(parents=True, exist_ok=True)

    for file in files:
        try:
            # 验证文件名和扩展名
            if not file.filename:
                errors.append({"file": "unknown", "error": "文件名为空"})
                continue

            ext = Path(file.filename).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                errors.append({
                    "file": file.filename,
                    "error": f"不支持的格式: {ext}, 支持的格式: {', '.join(SUPPORTED_EXT_LIST)}",
                })
                continue

            # 读取文件内容
            content = await file.read()

            # 验证文件大小
            if len(content) > MAX_FILE_SIZE:
                errors.append({
                    "file": file.filename,
                    "error": f"文件过大: {len(content) / 1024 / 1024:.1f}MB, 最大支持 {MAX_FILE_SIZE / 1024 / 1024:.0f}MB",
                })
                continue

            # 保存到文档目录
            file_path = doc_dir / file.filename
            with open(file_path, "wb") as f:
                f.write(content)

            # 添加到知识库（含 SHA256 去重检查）
            doc_meta = kb.add_document(str(file_path), skip_duplicate_check=skip_duplicate)

            # 检查是否为重复文件
            if doc_meta.get("duplicate"):
                duplicates.append({
                    "file": file.filename,
                    "existing_doc_id": doc_meta["doc_id"],
                    "existing_file_name": doc_meta["file_name"],
                    "message": "文件已存在（内容相同），跳过上传",
                })
                # 删除临时保存的文件（因为已存在）
                try:
                    os.remove(file_path)
                except Exception:
                    pass
                continue

            results.append(DocumentUploadResponse(
                doc_id=doc_meta["doc_id"],
                file_name=doc_meta["file_name"],
                file_size=doc_meta["file_size"],
                chunk_count=doc_meta["chunk_count"],
                char_count=doc_meta["char_count"],
                token_count=doc_meta.get("token_count", 0),
                index_time=doc_meta["index_time"],
                file_hash=doc_meta.get("file_hash", "")[:16] + "...",
                duplicate=False,
                message="上传成功",
            ))

        except Exception as e:
            errors.append({"file": file.filename, "error": str(e)})

    return {
        "success_count": len(results),
        "error_count": len(errors),
        "duplicate_count": len(duplicates),
        "results": [r.model_dump() for r in results],
        "duplicates": duplicates,
        "errors": errors,
    }


@router.get("/list")
async def list_documents():
    """列出所有已索引的文档"""
    kb = get_knowledge_base_service()
    docs = kb.list_documents()
    return {
        "total": len(docs),
        "documents": docs,
    }


@router.get("/stats")
async def knowledge_base_stats():
    """获取知识库统计信息（含重排/查询改写/父子切片状态）"""
    kb = get_knowledge_base_service()
    return kb.get_stats()


@router.get("/{doc_id}")
async def get_document(doc_id: str):
    """获取单个文档详情"""
    kb = get_knowledge_base_service()
    info = kb.get_document_info(doc_id)
    if not info:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    return info


@router.get("/{doc_id}/chunks")
async def get_document_chunks(
    doc_id: str,
    limit: int = Query(20, ge=1, le=100, description="每页数量"),
    offset: int = Query(0, ge=0, description="偏移量"),
):
    """
    获取文档的切片预览
    用于前端展示文档的切片结果
    """
    kb = get_knowledge_base_service()
    info = kb.get_document_info(doc_id)
    if not info:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")

    chunks_data = kb.get_document_chunks(doc_id, limit=limit, offset=offset)
    return chunks_data


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """删除文档（同时删除索引和原始文件）"""
    kb = get_knowledge_base_service()
    success = kb.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    return {"message": "删除成功", "doc_id": doc_id}


@router.post("/rebuild")
async def rebuild_index(request: RebuildRequest):
    """重建知识库索引"""
    kb = get_knowledge_base_service()
    total = kb.index_documents(force_rebuild=request.force)
    return {
        "message": "索引重建完成" if request.force else "索引更新完成",
        "total_chunks": total,
        "force": request.force,
    }


@router.post("/search")
async def search_documents(request: SearchRequest):
    """基础检索测试接口（不调用 LLM 和重排，仅返回混合检索结果）"""
    kb = get_knowledge_base_service()
    results = kb.query(request.question, top_k=request.top_k)
    return {
        "question": request.question,
        "total": len(results),
        "results": [
            {
                "content": r["content"][:500] + "..." if len(r["content"]) > 500 else r["content"],
                "source": r.get("source", ""),
                "page": r.get("page", 1),
                "section": r.get("section", ""),
                "score": r.get("score", 0),
                "retriever": r.get("retriever", ""),
                "doc_id": r.get("doc_id", ""),
            }
            for r in results
        ],
    }


@router.post("/search/enhanced")
async def search_enhanced(request: EnhancedSearchRequest):
    """
    增强检索测试接口（完整管线：查询改写 → 多路召回 → RRF 融合 → Cross-Encoder 重排）
    返回：检索结果 + 改写信息 + 重排状态 + 引用元数据
    """
    kb = get_knowledge_base_service()
    result = await kb.query_enhanced(request.question, top_k=request.top_k)

    # 精简返回（避免过大）
    return {
        "question": result["question"],
        "rewrite_used": result["rewrite_used"],
        "rerank_used": result["rerank_used"],
        "rewrite_info": result["rewrite_info"],
        "total": len(result["results"]),
        "results": [
            {
                "content": r["content"][:500] + "..." if len(r["content"]) > 500 else r["content"],
                "source": r.get("source", ""),
                "page": r.get("page", 1),
                "section": r.get("section", ""),
                "chunk_type": r.get("chunk_type", "text"),
                "score": r.get("score", 0),
                "rerank_score": r.get("rerank_score"),
                "original_score": r.get("original_score"),
                "retriever": r.get("retriever", ""),
                "doc_id": r.get("doc_id", ""),
                "has_parent_context": bool(r.get("parent_content")),
                "citation": r.get("citation", {}),
            }
            for r in result["results"]
        ],
    }
