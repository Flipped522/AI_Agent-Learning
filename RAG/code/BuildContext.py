from pathlib import Path
from dotenv import load_dotenv

# 以脚本所在目录（RAG_ 项目根目录）为基准，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

import hashlib
from langchain_core.documents import Document

SOURCE_DIR = PROJECT_DIR / "data"
DOCX_PATH = SOURCE_DIR / "第一章：什么是 Vibe Coding.docx"
PDF_PATH = SOURCE_DIR / "第一章：什么是 Vibe Coding.pdf"
for source_path in (DOCX_PATH, PDF_PATH):
    if not source_path.is_file():
        raise FileNotFoundError(f"找不到资料：{source_path}；请确认它与脚本同目录")
fingerprint = hashlib.sha256()
for source_path in (DOCX_PATH, PDF_PATH):
    fingerprint.update(source_path.name.encode("utf-8"))
    fingerprint.update(source_path.read_bytes())
CORPUS_FINGERPRINT = fingerprint.hexdigest()

from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_word_for_index():
    from docx import Document as WordDocument
    from docx.text.paragraph import Paragraph

    document = WordDocument(DOCX_PATH)
    blocks = []
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            if block.text.strip():
                blocks.append(block.text.strip())
        else:
            # 依照文件中的段落、表格顺序读取，表格逐行保存单元格关系。
            for row in block.rows:
                values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(values):
                    blocks.append(" | ".join(values))
    content = "\n\n".join(blocks)
    if not content.strip():
        raise ValueError("Word 没有读到正文，请检查文件或选择其他解析方式")
    return [Document(
        page_content=content,
        metadata={"source": DOCX_PATH.name, "subject": "Vibe Coding", "format": "docx"},
    )]

def load_pdf_for_index():
    import pymupdf

    documents = []
    with pymupdf.open(PDF_PATH) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text("text", sort=True).strip()
            if content:
                documents.append(Document(
                    page_content=content,
                    metadata={"source": PDF_PATH.name, "subject": "Vibe Coding",
                              "format": "pdf", "page": page_number},
                ))
    if not documents:
        raise ValueError("PDF 没有可提取的文本，请先使用 OCR 或 MinerU")
    return documents

def load_study_documents():
    word_documents = load_word_for_index()
    pdf_documents = load_pdf_for_index()
    documents = word_documents + pdf_documents
    print("Word 文档单元：", len(word_documents))
    print("PDF 文档单元：", len(pdf_documents))
    print("资料来源：", sorted({doc.metadata["source"] for doc in documents}))
    return documents

def split_documents(documents, chunk_size=400, chunk_overlap=50):
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("要求 0 <= chunk_overlap < chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "……", "，", " ", ""],
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        length_function=len, add_start_index=True,
    )
    chunks = [chunk for chunk in splitter.split_documents(documents)
              if chunk.page_content.strip()]
    counters = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        counters[source] = counters.get(source, 0) + 1
        chunk.metadata["chunk_id"] = counters[source]
    return chunks

def select_local_definition():
    chunks = split_documents(load_study_documents())
    selected = []
    for file_format in ("docx", "pdf"):
        candidates = [chunk for chunk in chunks if chunk.metadata.get("format") == file_format]
        chunk = next((item for item in candidates
                      if "Vibe Coding" in item.page_content and "自然语言" in item.page_content),
                     candidates[0] if candidates else None)
        if chunk is not None:
            selected.append({"id": len(selected) + 1, "distance": 0.0,
                             "entity": {"text": chunk.page_content, "metadata": chunk.metadata}})
    # 这里是从真实文件按词选片段，仅用于演示上下文格式，不声称执行了向量检索。
    return [selected]

def make_context(results, max_chars=6000):
    import re

    hits = results[0] if results else []
    parts, sources, seen_text = [], [], set()
    for hit in hits:
        entity = hit.get("entity", {})
        content = entity.get("text", "").strip()
        normalized = re.sub(r"\s+", "", content)
        if not content or normalized in seen_text:
            continue
        metadata = entity.get("metadata", {})
        number = len(parts) + 1
        page = metadata.get("page")
        location = f"第{page}页；" if page else ""
        block = (f"[{number}] {metadata.get('source', '未知来源')} / "
                 f"{location}块 {metadata.get('chunk_id', '未知')}\n{content}")
        if sum(map(len, parts)) + len(block) + 2 * len(parts) > max_chars:
            break
        parts.append(block)
        seen_text.add(normalized)
        sources.append({"number": number, "id": hit["id"], **metadata})
    return "\n\n".join(parts), sources

def main():
    # 本例专讲上下文格式，因此从真实文件按词选取定义片段。
    results = select_local_definition()
    context, sources = make_context(results)
    print("上下文：\n", context)
    print("来源：", sources)

if __name__ == "__main__":
    main()