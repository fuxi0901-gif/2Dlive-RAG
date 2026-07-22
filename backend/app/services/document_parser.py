"""
文档解析服务：支持多种文档格式解析为纯文本
对标国内大厂知识库产品的文档处理能力（阿里百炼 / 腾讯云知识库 / 飞书智能伙伴）

支持格式：
    - PDF (.pdf) - 含扫描版 OCR 支持
    - Word (.docx, .doc)
    - Excel (.xlsx, .xls)
    - PowerPoint (.pptx, .ppt)
    - Markdown (.md, .markdown)
    - 文本 (.txt, .log, .csv)
    - HTML (.html, .htm)
    - JSON (.json)
    - XML (.xml)
    - EPUB (.epub)
    - RTF (.rtf)
    - EML (.eml) - 邮件
    - 图片 (.png, .jpg, .jpeg, .bmp, .tiff, .webp) - OCR

特性：
    1. 自动检测扫描版 PDF，启用 OCR 识别
    2. 表格结构化输出为 Markdown 格式
    3. 图片 OCR 文字识别
    4. 编码自动检测
    5. 文档结构保留（标题层级、段落、列表）
"""
import os
import io
import re
from pathlib import Path
from typing import List, Dict, Optional

import chardet


# 支持的文件类型映射
SUPPORTED_EXTENSIONS = {
    # 文档类
    ".pdf": "pdf",
    ".docx": "word",
    ".doc": "word_legacy",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".log": "text",
    ".rtf": "rtf",
    ".epub": "epub",
    # 表格类
    ".xlsx": "excel",
    ".xls": "excel_legacy",
    ".csv": "csv",
    # 演示文稿
    ".pptx": "ppt",
    ".ppt": "ppt_legacy",
    # 网页/数据
    ".html": "html",
    ".htm": "html",
    ".json": "json",
    ".xml": "xml",
    # 邮件
    ".eml": "email",
    # 图片（OCR）
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".bmp": "image",
    ".tiff": "image",
    ".tif": "image",
    ".webp": "image",
}

# 最大文件大小（100MB，对标大厂限制）
MAX_FILE_SIZE = 100 * 1024 * 1024

# OCR 触发阈值：PDF 单页字符数低于此值视为扫描页
OCR_TEXT_THRESHOLD = 50


class DocumentParser:
    """多格式文档解析器"""

    # ============================================
    # OCR 引擎（懒加载，避免启动时卡顿）
    # ============================================
    _ocr_engine = None

    @classmethod
    def _get_ocr(cls):
        """获取 OCR 引擎单例（懒加载）"""
        if cls._ocr_engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                cls._ocr_engine = RapidOCR()
                print("[文档解析] OCR 引擎加载成功 (rapidocr_onnxruntime)")
            except Exception as e:
                print(f"[文档解析] OCR 引擎加载失败: {e}")
                cls._ocr_engine = False  # 标记不可用
        return cls._ocr_engine if cls._ocr_engine is not False else None

    @classmethod
    def _ocr_image(cls, image_bytes: bytes) -> str:
        """对图片字节执行 OCR，返回识别文本"""
        engine = cls._get_ocr()
        if engine is None:
            return ""

        try:
            result, _ = engine(image_bytes)
            if not result:
                return ""
            # result 是 [box, text, score] 列表
            lines = [item[1] for item in result if item and len(item) >= 2]
            return "\n".join(lines)
        except Exception as e:
            print(f"[文档解析] OCR 失败: {e}")
            return ""

    # ============================================
    # 通用工具
    # ============================================

    @staticmethod
    def detect_encoding(file_path: str) -> str:
        """检测文件编码"""
        with open(file_path, "rb") as f:
            raw_data = f.read(10000)  # 读取前 10KB 用于检测编码
        result = chardet.detect(raw_data)
        return result.get("encoding", "utf-8") or "utf-8"

    @staticmethod
    def read_text_file(file_path: str) -> str:
        """读取纯文本文件（自动检测编码）"""
        encoding = DocumentParser.detect_encoding(file_path)
        try:
            with open(file_path, "r", encoding=encoding, errors="ignore") as f:
                return f.read()
        except Exception:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()

    @staticmethod
    def _table_to_markdown(table: List[List]) -> str:
        """将二维表格转换为 Markdown 格式"""
        if not table or not table[0]:
            return ""

        rows = []
        for i, row in enumerate(table):
            # 清理单元格
            cells = [str(cell or "").strip() for cell in row]
            rows.append("| " + " | ".join(cells) + " |")
            # 第一行后添加分隔行
            if i == 0:
                rows.append("| " + " | ".join(["---"] * len(cells)) + " |")

        return "\n".join(rows)

    # ============================================
    # 各格式解析方法
    # ============================================

    @staticmethod
    def parse_pdf(file_path: str) -> Dict:
        """
        解析 PDF 文件
        - 优先使用 pdfplumber 提取文本层和表格
        - 自动检测扫描页，启用 OCR 回退
        """
        import pdfplumber

        pages = []
        ocr_used = False

        # 第一遍：尝试文本层提取
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                tables = page.extract_tables() or []

                # 表格转 Markdown
                table_md_parts = []
                for table in tables:
                    if table and len(table) > 1:
                        table_md_parts.append(DocumentParser._table_to_markdown(table))

                page_content = text.strip()
                if table_md_parts:
                    page_content += "\n\n" + "\n\n".join(table_md_parts)

                # 检测是否为扫描页（文本过少）
                if len(page_content.strip()) < OCR_TEXT_THRESHOLD:
                    # 用 PyMuPDF 渲染页面为图片，执行 OCR
                    try:
                        import fitz  # PyMuPDF
                        doc = fitz.open(file_path)
                        if page_num - 1 < len(doc):
                            pdf_page = doc[page_num - 1]
                            # 渲染为图片（DPI 200 平衡速度和精度）
                            pix = pdf_page.get_pixmap(dpi=200)
                            img_bytes = pix.tobytes("png")
                            ocr_text = DocumentParser._ocr_image(img_bytes)
                            if ocr_text.strip():
                                page_content = ocr_text.strip()
                                ocr_used = True
                            doc.close()
                    except Exception as e:
                        print(f"[文档解析] PDF OCR 失败 (page {page_num}): {e}")

                if page_content.strip():
                    pages.append({
                        "page": page_num,
                        "content": page_content,
                    })

        return {
            "content": "\n\n".join([p["content"] for p in pages]),
            "pages": pages,
            "metadata": {
                "total_pages": len(pages),
                "format": "pdf",
                "ocr_used": ocr_used,
            },
        }

    @staticmethod
    def parse_word(file_path: str) -> Dict:
        """解析 Word 文档（保留标题层级 + 表格结构化）"""
        from docx import Document

        doc = Document(file_path)
        paragraphs = []

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            # 保留段落样式信息（标题、正文等）
            style = para.style.name if para.style else "Normal"
            if "Heading 1" in style or "标题 1" in style:
                paragraphs.append(f"\n# {text}\n")
            elif "Heading 2" in style or "标题 2" in style:
                paragraphs.append(f"\n## {text}\n")
            elif "Heading 3" in style or "标题 3" in style:
                paragraphs.append(f"\n### {text}\n")
            elif "Heading" in style or "标题" in style:
                paragraphs.append(f"\n#### {text}\n")
            else:
                paragraphs.append(text)

        # 提取表格（Markdown 格式）
        table_count = 0
        for table in doc.tables:
            rows_data = []
            for row in table.rows:
                rows_data.append([cell.text.strip() for cell in row.cells])
            if rows_data:
                paragraphs.append("\n" + DocumentParser._table_to_markdown(rows_data) + "\n")
                table_count += 1

        content = "\n".join(paragraphs)
        return {
            "content": content,
            "pages": [{"page": 1, "content": content}],
            "metadata": {
                "format": "docx",
                "paragraphs": len(doc.paragraphs),
                "tables": table_count,
            },
        }

    @staticmethod
    def parse_excel(file_path: str) -> Dict:
        """解析 Excel 文件（每个工作表转为 Markdown 表格）"""
        from openpyxl import load_workbook

        wb = load_workbook(file_path, read_only=True, data_only=True)
        sheets = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = []
            for row in ws.iter_rows(values_only=True):
                # 过滤空行
                if any(cell is not None and str(cell).strip() for cell in row):
                    rows.append([str(cell or "").strip() for cell in row])

            if rows:
                # 转为 Markdown 表格
                table_md = DocumentParser._table_to_markdown(rows)
                sheets.append({
                    "sheet": sheet_name,
                    "content": f"## 工作表: {sheet_name}\n\n{table_md}",
                    "rows": len(rows),
                })

        wb.close()
        content = "\n\n".join([s["content"] for s in sheets])
        return {
            "content": content,
            "pages": sheets,
            "metadata": {
                "format": "xlsx",
                "sheets": len(sheets),
                "sheet_names": [s["sheet"] for s in sheets],
            },
        }

    @staticmethod
    def parse_csv(file_path: str) -> Dict:
        """解析 CSV 文件（转为 Markdown 表格）"""
        content = DocumentParser.read_text_file(file_path)
        # 简单转换为 Markdown 表格
        lines = [line for line in content.split("\n") if line.strip()]
        if lines:
            try:
                import csv
                reader = csv.reader(io.StringIO(content))
                rows = [[cell.strip() for cell in row] for row in reader]
                table_md = DocumentParser._table_to_markdown(rows)
                if table_md:
                    content = table_md
            except Exception:
                pass

        return {
            "content": content,
            "pages": [{"page": 1, "content": content}],
            "metadata": {"format": "csv"},
        }

    @staticmethod
    def parse_ppt(file_path: str) -> Dict:
        """解析 PowerPoint 文件（保留幻灯片结构 + 备注）"""
        from pptx import Presentation

        prs = Presentation(file_path)
        slides = []

        for slide_num, slide in enumerate(prs.slides, 1):
            texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        text = para.text.strip()
                        if text:
                            texts.append(text)
                # 提取表格
                if shape.has_table:
                    rows_data = []
                    for row in shape.table.rows:
                        rows_data.append([cell.text.strip() for cell in row.cells])
                    if rows_data:
                        texts.append(DocumentParser._table_to_markdown(rows_data))

            # 提取演讲者备注
            if slide.has_notes_slide:
                notes_text = slide.notes_slide.notes_text_frame.text.strip()
                if notes_text:
                    texts.append(f"[备注] {notes_text}")

            if texts:
                slides.append({
                    "slide": slide_num,
                    "content": "\n".join(texts),
                })

        content = "\n\n".join([f"## 幻灯片 {s['slide']}\n\n{s['content']}" for s in slides])
        return {
            "content": content,
            "pages": slides,
            "metadata": {
                "format": "pptx",
                "slides": len(slides),
            },
        }

    @staticmethod
    def parse_markdown(file_path: str) -> Dict:
        """解析 Markdown 文件（保留结构）"""
        content = DocumentParser.read_text_file(file_path)
        return {
            "content": content,
            "pages": [{"page": 1, "content": content}],
            "metadata": {"format": "markdown"},
        }

    @staticmethod
    def parse_html(file_path: str) -> Dict:
        """解析 HTML 文件，提取可见文本 + 表格结构化"""
        from bs4 import BeautifulSoup

        content = DocumentParser.read_text_file(file_path)
        soup = BeautifulSoup(content, "lxml")

        # 移除无关标签
        for tag in soup(["script", "style", "noscript", "meta", "link"]):
            tag.decompose()

        # 提取标题
        title = soup.title.string.strip() if soup.title and soup.title.string else ""

        # 提取表格并转为 Markdown
        for table in soup.find_all("table"):
            rows_data = []
            for tr in table.find_all("tr"):
                cells = tr.find_all(["td", "th"])
                rows_data.append([cell.get_text(strip=True) for cell in cells])
            if rows_data:
                table_md = DocumentParser._table_to_markdown(rows_data)
                table.replace_with(BeautifulSoup(f"\n{table_md}\n", "html.parser"))

        # 提取正文
        text = soup.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)

        result_content = f"# {title}\n\n{text}" if title else text
        return {
            "content": result_content,
            "pages": [{"page": 1, "content": result_content}],
            "metadata": {"format": "html", "title": title},
        }

    @staticmethod
    def parse_json(file_path: str) -> Dict:
        """解析 JSON 文件，转为可读文本"""
        import json

        content = DocumentParser.read_text_file(file_path)
        try:
            data = json.loads(content)
            text = DocumentParser._json_to_text(data, indent=0)
            return {
                "content": text,
                "pages": [{"page": 1, "content": text}],
                "metadata": {"format": "json"},
            }
        except json.JSONDecodeError as e:
            return {
                "content": content,
                "pages": [{"page": 1, "content": content}],
                "metadata": {"format": "json", "parse_error": str(e)},
            }

    @staticmethod
    def _json_to_text(data, indent: int = 0) -> str:
        """递归将 JSON 数据转为可读文本"""
        prefix = "  " * indent
        if isinstance(data, dict):
            lines = []
            for k, v in data.items():
                if isinstance(v, (dict, list)):
                    lines.append(f"{prefix}{k}:")
                    lines.append(DocumentParser._json_to_text(v, indent + 1))
                else:
                    lines.append(f"{prefix}{k}: {v}")
            return "\n".join(lines)
        elif isinstance(data, list):
            lines = []
            for i, item in enumerate(data, 1):
                lines.append(f"{prefix}[{i}]")
                lines.append(DocumentParser._json_to_text(item, indent + 1))
            return "\n".join(lines)
        else:
            return f"{prefix}{data}"

    @staticmethod
    def parse_xml(file_path: str) -> Dict:
        """解析 XML 文件"""
        from bs4 import BeautifulSoup

        content = DocumentParser.read_text_file(file_path)
        soup = BeautifulSoup(content, "xml")
        text = soup.get_text(separator="\n", strip=True)
        return {
            "content": text,
            "pages": [{"page": 1, "content": text}],
            "metadata": {"format": "xml"},
        }

    @staticmethod
    def parse_epub(file_path: str) -> Dict:
        """解析 EPUB 电子书"""
        import ebooklib
        from ebooklib import epub
        from bs4 import BeautifulSoup

        book = epub.read_epub(file_path, options={"ignore_ncx": True})
        chapters = []
        chapter_num = 0

        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            html_content = item.get_content().decode("utf-8", errors="ignore")
            soup = BeautifulSoup(html_content, "lxml")

            # 移除无关标签
            for tag in soup(["script", "style"]):
                tag.decompose()

            text = soup.get_text(separator="\n", strip=True)
            text = re.sub(r"\n{3,}", "\n\n", text)

            if text.strip():
                chapter_num += 1
                # 尝试提取章节标题
                title_tag = soup.find(["h1", "h2", "h3"])
                chapter_title = title_tag.get_text(strip=True) if title_tag else f"章节 {chapter_num}"

                chapters.append({
                    "page": chapter_num,
                    "content": f"## {chapter_title}\n\n{text}",
                })

        content = "\n\n".join([c["content"] for c in chapters])
        return {
            "content": content,
            "pages": chapters,
            "metadata": {
                "format": "epub",
                "chapters": len(chapters),
            },
        }

    @staticmethod
    def parse_rtf(file_path: str) -> Dict:
        """解析 RTF 富文本文件"""
        from striprtf.striprtf import rtf_to_text

        content = DocumentParser.read_text_file(file_path)
        text = rtf_to_text(content)
        # 清理多余空白
        text = re.sub(r"\n{3,}", "\n\n", text)
        return {
            "content": text,
            "pages": [{"page": 1, "content": text}],
            "metadata": {"format": "rtf"},
        }

    @staticmethod
    def parse_email(file_path: str) -> Dict:
        """解析 EML 邮件文件"""
        import email
        from email import policy

        with open(file_path, "rb") as f:
            msg = email.message_from_binary_file(f, policy=policy.default)

        # 提取邮件头
        subject = msg.get("Subject", "")
        sender = msg.get("From", "")
        to = msg.get("To", "")
        date = msg.get("Date", "")

        header_parts = []
        if subject:
            header_parts.append(f"# 主题: {subject}")
        if sender:
            header_parts.append(f"- 发件人: {sender}")
        if to:
            header_parts.append(f"- 收件人: {to}")
        if date:
            header_parts.append(f"- 日期: {date}")

        # 提取正文
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                disposition = str(part.get("Content-Disposition", ""))
                if "attachment" in disposition:
                    continue  # 跳过附件
                if content_type == "text/plain":
                    try:
                        body = part.get_content()
                        break
                    except Exception:
                        pass
                elif content_type == "text/html" and not body:
                    try:
                        html_content = part.get_content()
                        from bs4 import BeautifulSoup
                        soup = BeautifulSoup(html_content, "lxml")
                        body = soup.get_text(separator="\n", strip=True)
                    except Exception:
                        pass
        else:
            try:
                body = msg.get_content()
            except Exception:
                body = msg.get_payload(decode=True).decode("utf-8", errors="ignore")

        # 提取附件列表
        attachments = []
        for part in msg.walk():
            disposition = str(part.get("Content-Disposition", ""))
            if "attachment" in disposition:
                filename = part.get_filename()
                if filename:
                    attachments.append(filename)

        content_parts = header_parts
        if body.strip():
            content_parts.append(f"\n## 正文\n\n{body.strip()}")
        if attachments:
            content_parts.append("\n## 附件\n")
            for att in attachments:
                content_parts.append(f"- {att}")

        content = "\n".join(content_parts)
        return {
            "content": content,
            "pages": [{"page": 1, "content": content}],
            "metadata": {
                "format": "eml",
                "subject": subject,
                "attachments": len(attachments),
            },
        }

    @staticmethod
    def parse_image(file_path: str) -> Dict:
        """解析图片文件（OCR 识别文字）"""
        with open(file_path, "rb") as f:
            img_bytes = f.read()

        ocr_text = DocumentParser._ocr_image(img_bytes)

        if not ocr_text.strip():
            ocr_text = "[图片未识别到文字内容]"

        return {
            "content": ocr_text,
            "pages": [{"page": 1, "content": ocr_text}],
            "metadata": {
                "format": "image",
                "ocr_used": True,
                "file_ext": Path(file_path).suffix.lower(),
            },
        }

    # ============================================
    # 统一解析入口
    # ============================================

    @staticmethod
    def parse(file_path: str) -> Dict:
        """
        根据文件扩展名自动选择解析器
        返回: {
            "content": 完整文本,
            "pages": 分页内容,
            "metadata": 文档元数据
        }
        """
        file_path = str(file_path)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        # 检查文件大小
        file_size = os.path.getsize(file_path)
        if file_size > MAX_FILE_SIZE:
            raise ValueError(f"文件过大: {file_size / 1024 / 1024:.1f}MB，最大支持 {MAX_FILE_SIZE / 1024 / 1024:.0f}MB")

        ext = Path(file_path).suffix.lower()
        file_type = SUPPORTED_EXTENSIONS.get(ext)

        if not file_type:
            raise ValueError(f"不支持的文件格式: {ext}。支持的格式: {', '.join(SUPPORTED_EXTENSIONS.keys())}")

        print(f"[文档解析] 正在解析 {ext} 文件: {Path(file_path).name}")

        try:
            if file_type == "pdf":
                result = DocumentParser.parse_pdf(file_path)
            elif file_type == "word":
                result = DocumentParser.parse_word(file_path)
            elif file_type == "excel":
                result = DocumentParser.parse_excel(file_path)
            elif file_type == "csv":
                result = DocumentParser.parse_csv(file_path)
            elif file_type == "ppt":
                result = DocumentParser.parse_ppt(file_path)
            elif file_type == "markdown":
                result = DocumentParser.parse_markdown(file_path)
            elif file_type == "html":
                result = DocumentParser.parse_html(file_path)
            elif file_type == "json":
                result = DocumentParser.parse_json(file_path)
            elif file_type == "xml":
                result = DocumentParser.parse_xml(file_path)
            elif file_type == "epub":
                result = DocumentParser.parse_epub(file_path)
            elif file_type == "rtf":
                result = DocumentParser.parse_rtf(file_path)
            elif file_type == "email":
                result = DocumentParser.parse_email(file_path)
            elif file_type == "image":
                result = DocumentParser.parse_image(file_path)
            elif file_type in ("text", "word_legacy", "excel_legacy", "ppt_legacy"):
                # 旧格式降级为文本处理
                text = DocumentParser.read_text_file(file_path)
                result = {
                    "content": text,
                    "pages": [{"page": 1, "content": text}],
                    "metadata": {"format": file_type, "note": "旧格式按文本处理"},
                }
            else:
                text = DocumentParser.read_text_file(file_path)
                result = {
                    "content": text,
                    "pages": [{"page": 1, "content": text}],
                    "metadata": {"format": "text"},
                }

            # 补充元数据
            result["metadata"]["file_name"] = Path(file_path).name
            result["metadata"]["file_size"] = file_size
            result["metadata"]["file_ext"] = ext
            result["metadata"]["file_type"] = file_type

            char_count = len(result["content"])
            ocr_flag = " (含OCR)" if result["metadata"].get("ocr_used") else ""
            print(f"[文档解析] 解析成功: {char_count} 字符, {len(result['pages'])} 个分页{ocr_flag}")
            return result

        except Exception as e:
            print(f"[文档解析] 解析失败: {e}")
            raise


# 全局单例
_parser: DocumentParser | None = None


def get_document_parser() -> DocumentParser:
    """获取文档解析器单例"""
    global _parser
    if _parser is None:
        _parser = DocumentParser()
    return _parser
