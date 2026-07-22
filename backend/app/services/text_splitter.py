"""
智能文本切片服务（对标国内大厂 RAG 知识库切片策略）

核心能力：
    1. 结构感知切分：识别 Markdown 标题、表格、代码块、列表，避免破坏结构
    2. 中文优化的递归字符切分：保留句子完整性
    3. 父子切片（Parent-Child）：小切片用于检索，大切片用于上下文生成
    4. Token 精确计量：使用 tiktoken 计算真实 Token 数（影响 LLM 成本）
    5. 重叠切片：避免语义断裂
    6. 智能合并：过小切片自动合并，过大切片强制切分

对标产品：
    - 阿里百炼：结构化切分 + 父子切片
    - 腾讯云知识库：表格/代码保护
    - 飞书智能伙伴：语义边界识别
"""
import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field


# ============================================
# Token 计数器（tiktoken 优先，回退到字符数）
# ============================================
class TokenCounter:
    """统一的 Token 计数器"""

    _encoder = None
    _available: Optional[bool] = None

    @classmethod
    def _get_encoder(cls):
        if cls._available is None:
            try:
                import tiktoken
                # 使用 cl100k_base（GPT-4/DeepSeek 通用编码器）
                cls._encoder = tiktoken.get_encoding("cl100k_base")
                cls._available = True
                print("[TokenCounter] tiktoken 加载成功 (cl100k_base)")
            except Exception as e:
                print(f"[TokenCounter] tiktoken 不可用，回退到字符计数: {e}")
                cls._available = False
        return cls._encoder if cls._available else None

    @classmethod
    def count(cls, text: str) -> int:
        """计算文本的 Token 数"""
        if not text:
            return 0
        encoder = cls._get_encoder()
        if encoder is not None:
            try:
                return len(encoder.encode(text))
            except Exception:
                pass
        # 回退：中文按 1.5 字符/token，英文按 4 字符/token 估算
        cn_chars = len(re.findall(r"[\u4e00-\u9fa5]", text))
        other_chars = len(text) - cn_chars
        return int(cn_chars * 1.5 + other_chars / 4)


@dataclass
class Chunk:
    """文档切片"""
    content: str
    source: str
    chunk_index: int
    page: int = 1
    section: str = ""
    token_count: int = 0
    # 父子切片相关
    parent_id: Optional[str] = None  # 父切片 ID
    parent_content: Optional[str] = None  # 父切片内容（更大上下文）
    # 结构标记
    chunk_type: str = "text"  # text / table / code / list / heading
    # 元数据
    metadata: Dict = field(default_factory=dict)
    # 字符位置（用于精确引用溯源）
    char_start: int = 0
    char_end: int = 0


class SmartTextSplitter:
    """智能文本切片器（结构感知 + 父子切片）"""

    # 中文句子结束符
    CN_SENTENCE_END = "。！？；…"
    # 英文句子结束符
    EN_SENTENCE_END = ".!?;"
    # 段落分隔符
    PARAGRAPH_SEP = "\n\n"
    # 行分隔符
    LINE_SEP = "\n"

    # 结构识别正则
    # Markdown 表格行（| 开头）
    TABLE_ROW_PATTERN = r"^\|.*\|\s*$"
    # 代码块开始/结束
    CODE_FENCE_PATTERN = r"^```"
    # 列表项
    LIST_ITEM_PATTERN = r"^[\s]*[-*+]\s+|^\d+\.\s+"
    # 标题
    HEADING_PATTERN = r"^#{1,6}\s+.+"

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1500,
        # 父子切片配置
        enable_parent_child: bool = True,
        parent_chunk_size: int = 1500,  # 父切片大小（约 3x 子切片）
        parent_overlap: int = 200,
        # Token 计量
        use_token_count: bool = True,
    ):
        """
        Args:
            chunk_size: 目标切片大小（字符数或 Token 数）
            chunk_overlap: 切片重叠大小
            min_chunk_size: 最小切片大小（小于此值合并到上一片）
            max_chunk_size: 最大切片大小（超过此值强制切分）
            enable_parent_child: 是否启用父子切片
            parent_chunk_size: 父切片大小（用于提供上下文）
            parent_overlap: 父切片重叠
            use_token_count: 是否使用 Token 计量（False 则用字符数）
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.enable_parent_child = enable_parent_child
        self.parent_chunk_size = parent_chunk_size
        self.parent_overlap = parent_overlap
        self.use_token_count = use_token_count

    # ============================================
    # 长度计算
    # ============================================

    def _length(self, text: str) -> int:
        """计算文本长度（Token 或字符）"""
        if self.use_token_count:
            return TokenCounter.count(text)
        return len(text)

    # ============================================
    # 1. 结构识别：将文本拆分为结构块
    # ============================================

    def _split_by_structure(self, text: str) -> List[Dict]:
        """
        按文档结构拆分为块
        识别：标题、段落、表格、代码块、列表
        返回: [{"type": "heading"/"paragraph"/"table"/"code"/"list", "content": "..."}]
        """
        blocks: List[Dict] = []
        lines = text.split("\n")
        i = 0
        n = len(lines)

        while i < n:
            line = lines[i]
            stripped = line.strip()

            # 跳过空行
            if not stripped:
                i += 1
                continue

            # 1. 标题
            if re.match(self.HEADING_PATTERN, stripped):
                blocks.append({"type": "heading", "content": stripped})
                i += 1
                continue

            # 2. 代码块
            if re.match(self.CODE_FENCE_PATTERN, stripped):
                code_lines = [line]
                i += 1
                while i < n:
                    code_lines.append(lines[i])
                    if re.match(self.CODE_FENCE_PATTERN, lines[i].strip()) and i > 0:
                        # 检查是否是闭合的 ```
                        # 第一个 ``` 后，遇到下一个 ``` 就是结束
                        if len(code_lines) > 1:
                            break
                    i += 1
                i += 1  # 跳过结束的 ```
                blocks.append({"type": "code", "content": "\n".join(code_lines)})
                continue

            # 3. 表格（连续的 | 开头行）
            if re.match(self.TABLE_ROW_PATTERN, stripped):
                table_lines = [line]
                i += 1
                while i < n and re.match(self.TABLE_ROW_PATTERN, lines[i].strip()):
                    table_lines.append(lines[i])
                    i += 1
                blocks.append({"type": "table", "content": "\n".join(table_lines)})
                continue

            # 4. 列表（连续的列表项）
            if re.match(self.LIST_ITEM_PATTERN, stripped):
                list_lines = [line]
                i += 1
                while i < n:
                    next_stripped = lines[i].strip()
                    # 列表项或缩进内容
                    if (re.match(self.LIST_ITEM_PATTERN, next_stripped)
                        or (lines[i].startswith(("  ", "\t")) and next_stripped)
                        or not next_stripped):
                        if next_stripped:
                            list_lines.append(lines[i])
                        i += 1
                    else:
                        break
                blocks.append({"type": "list", "content": "\n".join(list_lines)})
                continue

            # 5. 普通段落（收集到空行）
            para_lines = [line]
            i += 1
            while i < n:
                next_line = lines[i]
                next_stripped = next_line.strip()
                # 遇到空行、标题、代码块、表格、列表就停止
                if (not next_stripped
                    or re.match(self.HEADING_PATTERN, next_stripped)
                    or re.match(self.CODE_FENCE_PATTERN, next_stripped)
                    or re.match(self.TABLE_ROW_PATTERN, next_stripped)
                    or re.match(self.LIST_ITEM_PATTERN, next_stripped)):
                    break
                para_lines.append(next_line)
                i += 1
            blocks.append({"type": "paragraph", "content": "\n".join(para_lines)})

        return blocks

    # ============================================
    # 2. 句子级切分
    # ============================================

    def split_by_sentences(self, text: str) -> List[str]:
        """按句子切分（中英文混合支持）"""
        pattern = rf"([^{self.CN_SENTENCE_END}{self.EN_SENTENCE_END}]*[{self.CN_SENTENCE_END}{self.EN_SENTENCE_END}])"
        sentences = re.split(pattern, text)
        return [s.strip() for s in sentences if s.strip()]

    # ============================================
    # 3. 标题识别（章节切分）
    # ============================================

    def detect_sections(self, text: str) -> List[Dict]:
        """
        识别文档中的标题/章节结构
        支持 Markdown 标题、Word 标题样式标记、中文数字标题
        """
        sections = []
        current_section = ""
        current_content_lines = []

        lines = text.split("\n")
        title_patterns = [
            r"^#{1,6}\s+.+",  # Markdown 标题
            r"^\[Heading\d?\]\s+.+",  # Word 标题样式标记
            r"^\[标题\d?\]\s+.+",  # Word 中文标题样式
            r"^第[一二三四五六七八九十百千零\d]+[章节条部分]\s*.+",  # 中文章节
            r"^\d+(\.\d+)*\s+.+",  # 数字编号标题
            r"^[一二三四五六七八九十]+[、.]\s*.+",  # 中文数字编号
        ]

        for line in lines:
            is_title = any(re.match(p, line.strip()) for p in title_patterns)

            if is_title and current_content_lines:
                sections.append({
                    "section": current_section,
                    "content": "\n".join(current_content_lines).strip(),
                })
                current_section = line.strip()
                current_content_lines = []
            else:
                current_content_lines.append(line)

        if current_content_lines:
            content = "\n".join(current_content_lines).strip()
            if content:
                sections.append({
                    "section": current_section,
                    "content": content,
                })

        return sections

    # ============================================
    # 4. 递归字符切分（中文优化）
    # ============================================

    def recursive_split(
        self,
        text: str,
        separators: Optional[List[str]] = None,
    ) -> List[str]:
        """递归字符切分：按优先级依次尝试不同分隔符"""
        if separators is None:
            separators = [
                self.PARAGRAPH_SEP,
                self.LINE_SEP,
                f"[{self.CN_SENTENCE_END}]",
                f"[{self.EN_SENTENCE_END}]",
                "[，,]",
                "[、]",
                " ",
                "",
            ]

        final_chunks = []
        self._recursive_split_helper(text, separators, final_chunks)
        return final_chunks

    def _recursive_split_helper(
        self,
        text: str,
        separators: List[str],
        final_chunks: List[str],
    ):
        """递归切分辅助函数"""
        if self._length(text) <= self.chunk_size:
            if text.strip():
                final_chunks.append(text.strip())
            return

        separator = separators[-1]
        new_separators = []
        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                new_separators = []
                break
            if re.search(sep, text):
                separator = sep
                new_separators = separators[i + 1:]
                break

        if separator == "":
            # 字符级切分（兜底）
            total = len(text)
            step = max(self.chunk_size, 1)
            for i in range(0, total, step):
                chunk = text[i:i + step]
                if chunk.strip():
                    final_chunks.append(chunk.strip())
        else:
            splits = re.split(f"({separator})", text)
            merged = []
            for i in range(0, len(splits), 2):
                if i + 1 < len(splits):
                    merged.append(splits[i] + splits[i + 1])
                else:
                    merged.append(splits[i])

            current_chunk = ""
            for split in merged:
                if not split.strip():
                    continue

                if self._length(split) > self.chunk_size:
                    if current_chunk.strip():
                        final_chunks.append(current_chunk.strip())
                        current_chunk = ""
                    self._recursive_split_helper(split, new_separators, final_chunks)
                    continue

                if self._length(current_chunk) + self._length(split) <= self.chunk_size:
                    current_chunk += split
                else:
                    if current_chunk.strip():
                        final_chunks.append(current_chunk.strip())
                    current_chunk = split

            if current_chunk.strip():
                final_chunks.append(current_chunk.strip())

    # ============================================
    # 5. 重叠切片
    # ============================================

    def add_overlap(self, chunks: List[str]) -> List[str]:
        """为切片添加重叠（提升检索连贯性）"""
        if self.chunk_overlap <= 0 or len(chunks) <= 1:
            return chunks

        overlapped = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped.append(chunk)
            else:
                prev_chunk = chunks[i - 1]
                # 按字符取重叠（Token 计算复杂，重叠用字符即可）
                overlap_text = prev_chunk[-self.chunk_overlap:] if len(prev_chunk) > self.chunk_overlap else prev_chunk
                overlapped.append(overlap_text + chunk)

        return overlapped

    # ============================================
    # 6. 合并过小切片 / 切分超大切片
    # ============================================

    def merge_small_chunks(self, chunks: List[str]) -> List[str]:
        """合并过小的切片"""
        if not chunks:
            return chunks

        merged = []
        current = chunks[0]

        for chunk in chunks[1:]:
            if self._length(current) < self.min_chunk_size:
                current = current + "\n" + chunk
            else:
                merged.append(current)
                current = chunk

        merged.append(current)
        return merged

    def split_oversized(self, chunks: List[str]) -> List[str]:
        """强制切分超过 max_chunk_size 的切片"""
        result = []
        for chunk in chunks:
            if self._length(chunk) > self.max_chunk_size:
                sub_chunks = self.recursive_split(chunk)
                result.extend(sub_chunks)
            else:
                result.append(chunk)
        return result

    # ============================================
    # 7. 父子切片生成
    # ============================================

    def _build_parent_chunks(
        self,
        child_chunks: List[Chunk],
        full_text: str,
    ) -> List[Chunk]:
        """
        为子切片生成父切片（更大的上下文窗口）
        策略：将相邻的 3-5 个子切片合并为一个父切片
        """
        if not child_chunks or not self.enable_parent_child:
            return child_chunks

        parent_size = self.parent_chunk_size
        children_per_parent = max(1, parent_size // max(self.chunk_size, 1))

        parents: List[Tuple[int, str]] = []  # (start_child_idx, parent_content)
        current_parent_content = ""
        current_start = 0
        count_in_current = 0

        for i, child in enumerate(child_chunks):
            if count_in_current == 0:
                current_start = i
                current_parent_content = child.content
                count_in_current = 1
            else:
                # 如果加入后不超过父切片大小，则合并
                candidate = current_parent_content + "\n\n" + child.content
                if self._length(candidate) <= parent_size and count_in_current < children_per_parent * 2:
                    current_parent_content = candidate
                    count_in_current += 1
                else:
                    # 保存当前父切片
                    parents.append((current_start, current_parent_content))
                    current_start = i
                    current_parent_content = child.content
                    count_in_current = 1

        # 最后一个
        if current_parent_content:
            parents.append((current_start, current_parent_content))

        # 为子切片分配父切片
        parent_id_counter = 0
        for start_idx, parent_content in parents:
            parent_id = f"parent_{parent_id_counter}"
            parent_id_counter += 1
            end_idx = min(start_idx + children_per_parent * 2, len(child_chunks))
            for j in range(start_idx, end_idx):
                # 只为相邻的子切片分配（启发式：检查内容是否在父切片中）
                if child_chunks[j].content[:50] in parent_content:
                    child_chunks[j].parent_id = parent_id
                    child_chunks[j].parent_content = parent_content

        return child_chunks

    # ============================================
    # 主切分入口
    # ============================================

    def split_text(
        self,
        text: str,
        source: str = "",
        page: int = 1,
        section: str = "",
    ) -> List[Chunk]:
        """
        智能切分文本
        策略：
            1. 先按章节标题切分（保留结构）
            2. 章节内按结构块（表格/代码/列表/段落）切分
            3. 结构块内递归切分到目标大小
            4. 添加重叠、合并小片、切分大片
            5. 生成父子切片关系
        """
        if not text or not text.strip():
            return []

        print(f"[切片器] 开始切分: {self._length(text)} tokens, 目标 {self.chunk_size} tokens/片")

        # 1. 按章节切分
        sections = self.detect_sections(text)
        if not sections:
            sections = [{"section": section, "content": text}]

        all_chunks: List[Chunk] = []
        chunk_index = 0
        char_offset = 0  # 用于精确引用溯源

        for sec in sections:
            sec_title = sec["section"]
            sec_content = sec["content"]

            if not sec_content.strip():
                continue

            # 2. 按结构块切分（表格/代码/列表/段落不会被切断）
            blocks = self._split_by_structure(sec_content)

            for block in blocks:
                block_type = block["type"]
                block_content = block["content"]

                if not block_content.strip():
                    continue

                # 表格/代码块：尽量保持完整，超过 max 才切
                if block_type in ("table", "code"):
                    if self._length(block_content) <= self.max_chunk_size:
                        # 保持完整
                        final_content = block_content
                        if sec_title and not block_content.startswith(sec_title):
                            final_content = f"[{sec_title}]\n{block_content}"
                        all_chunks.append(Chunk(
                            content=final_content,
                            source=source,
                            chunk_index=chunk_index,
                            page=page,
                            section=sec_title,
                            token_count=self._length(final_content),
                            chunk_type=block_type,
                            char_start=char_offset,
                            char_end=char_offset + len(block_content),
                        ))
                        chunk_index += 1
                        char_offset += len(block_content) + 1
                        continue
                    # 超大表格/代码块也要切
                    sub_chunks = self.recursive_split(block_content)
                else:
                    # 段落/列表/标题：递归切分
                    sub_chunks = self.recursive_split(block_content)

                # 合并过小切片
                sub_chunks = self.merge_small_chunks(sub_chunks)
                # 切分过大切片
                sub_chunks = self.split_oversized(sub_chunks)
                # 添加重叠
                sub_chunks = self.add_overlap(sub_chunks)

                # 创建 Chunk 对象
                for chunk_text in sub_chunks:
                    if not chunk_text.strip():
                        continue
                    final_content = chunk_text
                    if sec_title and not chunk_text.startswith(sec_title):
                        final_content = f"[{sec_title}]\n{chunk_text}"

                    all_chunks.append(Chunk(
                        content=final_content,
                        source=source,
                        chunk_index=chunk_index,
                        page=page,
                        section=sec_title,
                        token_count=self._length(final_content),
                        chunk_type=block_type if block_type != "heading" else "text",
                        char_start=char_offset,
                        char_end=char_offset + len(chunk_text),
                    ))
                    chunk_index += 1
                    char_offset += len(chunk_text) + 1

        # 3. 生成父子切片
        if self.enable_parent_child:
            all_chunks = self._build_parent_chunks(all_chunks, text)

        print(f"[切片器] 切分完成: {len(all_chunks)} 个片段 "
              f"(含父子关系: {sum(1 for c in all_chunks if c.parent_id)} 个子切片有父切片)")
        return all_chunks

    def split_document(self, parsed_doc: Dict, source: str = "") -> List[Chunk]:
        """
        切分已解析的文档
        Args:
            parsed_doc: DocumentParser.parse() 的返回结果
            source: 文档来源标识
        """
        all_chunks: List[Chunk] = []
        chunk_index = 0

        for page_info in parsed_doc.get("pages", []):
            page_num = page_info.get("page", 1)
            page_content = page_info.get("content", "")

            if not page_content.strip():
                continue

            chunks = self.split_text(
                page_content,
                source=source or parsed_doc.get("metadata", {}).get("file_name", ""),
                page=page_num,
            )

            # 重新编号
            for chunk in chunks:
                chunk.chunk_index = chunk_index
                chunk_index += 1

            all_chunks.extend(chunks)

        return all_chunks


# 全局单例
_splitter: SmartTextSplitter | None = None


def get_text_splitter() -> SmartTextSplitter:
    """获取文本切片器单例"""
    global _splitter
    if _splitter is None:
        import os
        chunk_size = int(os.getenv("CHUNK_SIZE", "500"))
        chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "50"))
        enable_parent = os.getenv("ENABLE_PARENT_CHILD", "true").lower() == "true"
        parent_size = int(os.getenv("PARENT_CHUNK_SIZE", "1500"))
        use_token = os.getenv("USE_TOKEN_COUNT", "true").lower() == "true"
        _splitter = SmartTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            enable_parent_child=enable_parent,
            parent_chunk_size=parent_size,
            use_token_count=use_token,
        )
    return _splitter
