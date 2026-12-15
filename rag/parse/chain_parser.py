"""
通用文件解析模块
基于 langchain unstructured 系列 Loader，根据文件后缀自动选择解析器。
整合 load -> handler -> split 的完整链路。

支持格式：pdf / docx / md / html / xlsx / pptx / txt / csv / jpg / png
"""

import os
import re
import json
import logging
import importlib
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# ── 文件后缀 -> (模块路径, Loader类名) ──────────────────────────
_LOADER_REGISTRY = {
    ".pdf":  ("langchain_community.document_loaders", "UnstructuredPDFLoader"),
    ".docx": ("langchain_community.document_loaders", "UnstructuredWordDocumentLoader"),
    ".doc":  ("langchain_community.document_loaders", "UnstructuredWordDocumentLoader"),
    ".md":   ("langchain_community.document_loaders", "UnstructuredMarkdownLoader"),
    ".html": ("langchain_community.document_loaders", "UnstructuredHTMLLoader"),
    ".htm":  ("langchain_community.document_loaders", "UnstructuredHTMLLoader"),
    ".xlsx": ("langchain_community.document_loaders", "UnstructuredExcelLoader"),
    ".xls":  ("langchain_community.document_loaders", "UnstructuredExcelLoader"),
    ".pptx": ("langchain_community.document_loaders", "UnstructuredPowerPointLoader"),
    ".ppt":  ("langchain_community.document_loaders", "UnstructuredPowerPointLoader"),
    ".txt":  ("langchain_community.document_loaders", "UnstructuredFileLoader"),
    ".csv":  ("langchain_community.document_loaders", "UnstructuredCSVLoader"),
    ".log":  ("langchain_community.document_loaders", "UnstructuredFileLoader"),
    ".jpg":  ("langchain_community.document_loaders", "UnstructuredImageLoader"),
    ".jpeg": ("langchain_community.document_loaders", "UnstructuredImageLoader"),
    ".png":  ("langchain_community.document_loaders", "UnstructuredImageLoader"),
}

# ── 各格式默认 Loader 参数 ──────────────────────────────────────
_LOADER_DEFAULT_KWARGS = {
    ".pdf":  {"mode": "elements", "strategy": "fast", "languages": ["eng", "chi_sim"]},
    ".docx": {"mode": "elements", "strategy": "fast"},
    ".doc":  {"mode": "elements", "strategy": "fast"},
    ".md":   {"mode": "elements", "strategy": "fast"},
    ".html": {"mode": "elements"},
    ".htm":  {"mode": "elements"},
    ".xlsx": {"mode": "elements"},
    ".xls":  {"mode": "elements"},
    ".pptx": {"mode": "elements", "strategy": "fast"},
    ".ppt":  {"mode": "elements", "strategy": "fast"},
    ".txt":  {"mode": "elements"},
    ".csv":  {"mode": "elements"},
    ".log":  {"mode": "elements"},
    ".jpg":  {"mode": "elements", "strategy": "hi_res"},
    ".jpeg": {"mode": "elements", "strategy": "hi_res"},
    ".png":  {"mode": "elements", "strategy": "hi_res"},
}

# ── 默认分块器（与 text_spliter.py 保持一致） ───────────────────
DEFAULT_SPLITTER = RecursiveCharacterTextSplitter(
    separators=["\n\n", "。"],
    chunk_size=400,
    chunk_overlap=40,
)


def _build_loader(file_path: str, **override_kwargs):
    """根据文件后缀动态构建 Loader 实例。"""
    ext = Path(file_path).suffix.lower()
    if ext not in _LOADER_REGISTRY:
        raise ValueError(f"不支持的文件格式: {ext}，当前支持: {list(_LOADER_REGISTRY.keys())}")

    module_path, class_name = _LOADER_REGISTRY[ext]
    module = importlib.import_module(module_path)
    loader_cls = getattr(module, class_name)

    kwargs = dict(_LOADER_DEFAULT_KWARGS.get(ext, {}))
    kwargs.update(override_kwargs)
    return loader_cls(file_path, **kwargs)


def _clean_content(documents: List[Document]) -> List[Document]:
    """清洗文档内容，与 handler/file_handler.py 逻辑一致。"""
    cleaned_docs = []
    for doc in documents:
        text = doc.page_content
        text = re.sub(r"\n{2,}", "\n\n", text)
        text = text.strip()

        allowed_types = (str, int, float, bool)
        for key, value in doc.metadata.items():
            if not isinstance(value, allowed_types):
                try:
                    doc.metadata[key] = json.dumps(value, ensure_ascii=False)
                except (TypeError, ValueError):
                    doc.metadata[key] = str(value)

        doc.page_content = text
        cleaned_docs.append(doc)
    return cleaned_docs


# ── 对外接口 ────────────────────────────────────────────────────

def parse_file(file_path: str, do_clean: bool = True, **loader_kwargs) -> List[Document]:
    """
    解析单个文件，返回 Document 列表。

    Args:
        file_path:     文件路径
        do_clean:      是否清洗内容（默认 True）
        **loader_kwargs: 覆盖默认 Loader 参数

    Returns:
        List[Document]: page_content + metadata(source, file_type, file_name)
    """
    file_path = str(Path(file_path).resolve())
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    ext = Path(file_path).suffix.lower()
    logger.info(f"开始解析: {file_path} (格式: {ext})")

    loader = _build_loader(file_path, **loader_kwargs)
    documents = loader.load()

    # 注入来源元数据
    for doc in documents:
        doc.metadata.setdefault("source", file_path)
        doc.metadata.setdefault("file_type", ext)
        doc.metadata.setdefault("file_name", os.path.basename(file_path))

    if do_clean:
        documents = _clean_content(documents)

    logger.info(f"解析完成: {os.path.basename(file_path)}，共 {len(documents)} 个片段")
    return documents


def parse_and_split(
    file_path: str,
    splitter: Optional[RecursiveCharacterTextSplitter] = None,
    **loader_kwargs,
) -> List[Document]:
    """
    解析文件并进行文本分块。

    Args:
        file_path: 文件路径
        splitter:  自定义分块器，默认使用 DEFAULT_SPLITTER
        **loader_kwargs: 覆盖默认 Loader 参数

    Returns:
        List[Document]: 分块后的文档列表
    """
    documents = parse_file(file_path, **loader_kwargs)
    splitter = splitter or DEFAULT_SPLITTER
    chunks = splitter.split_documents(documents)
    logger.info(f"分块完成: {os.path.basename(file_path)}，共 {len(chunks)} 个块")
    return chunks


def parse_files(file_paths: List[str], **loader_kwargs) -> List[Document]:
    """批量解析多个文件，跳过解析失败的文件。"""
    all_docs = []
    for fp in file_paths:
        try:
            docs = parse_file(fp, **loader_kwargs)
            all_docs.extend(docs)
        except Exception as e:
            logger.error(f"解析失败: {fp}，原因: {e}")
    return all_docs


def parse_directory(
    dir_path: str,
    extensions: Optional[List[str]] = None,
    recursive: bool = True,
    **loader_kwargs,
) -> List[Document]:
    """
    解析目录下所有支持格式的文件。

    Args:
        dir_path:   目录路径
        extensions: 限定后缀列表（如 [".pdf", ".docx"]），None 则解析全部支持格式
        recursive:  是否递归子目录
        **loader_kwargs: 覆盖默认 Loader 参数
    """
    dir_path = Path(dir_path).resolve()
    if not dir_path.is_dir():
        raise NotADirectoryError(f"目录不存在: {dir_path}")

    allowed = set(extensions) if extensions else set(_LOADER_REGISTRY.keys())
    pattern = "**/*" if recursive else "*"
    file_paths = [str(p) for p in dir_path.glob(pattern) if p.is_file() and p.suffix.lower() in allowed]

    logger.info(f"扫描目录: {dir_path}，发现 {len(file_paths)} 个可解析文件")
    return parse_files(file_paths, **loader_kwargs)


def get_supported_extensions() -> List[str]:
    """返回当前支持的文件后缀列表。"""
    return list(_LOADER_REGISTRY.keys())


# ── 直接运行示例 ────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    if len(sys.argv) < 2:
        print("用法: python file_parser.py <文件路径或目录>")
        print(f"支持格式: {', '.join(get_supported_extensions())}")
        sys.exit(1)

    target = sys.argv[1]

    if os.path.isfile(target):
        docs = parse_and_split(target)
    elif os.path.isdir(target):
        docs = parse_directory(target)
    else:
        print(f"路径不存在: {target}")
        sys.exit(1)

    print(f"\n共解析出 {len(docs)} 个文档块：")
    for i, doc in enumerate(docs[:5]):
        preview = doc.page_content[:150].replace("\n", " ")
        print(f"  [{i+1}] {doc.metadata.get('file_name', '?')} | {preview}...")
