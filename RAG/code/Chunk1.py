from pathlib import Path

from dotenv import load_dotenv

# 以脚本所在目录（RAG_ 项目根目录）为检索目标，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

from langchain_core.documents import Document

SOURCE_DIR = PROJECT_DIR / "data"
MARKDOWN_FILES = sorted(SOURCE_DIR.glob("*.md"))
WORD_FILES = sorted(SOURCE_DIR.glob("*.docx"))
PDF_FILES = sorted(SOURCE_DIR.glob("*.pdf"))

CHUNK_SIZE = 800      # 单个文本块的最大字符数
CHUNK_OVERLAP = 100   # 相邻文本块之间保留的重叠字符数


def load_markdown_files(paths):
    """直接读取 Markdown 正文，每个文件生成一个 Document。"""
    documents = []
    for markdown_path in paths:
        text = markdown_path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
        if not text:
            continue
        documents.append(Document(
            page_content=text,
            metadata={"source": markdown_path.name, "format": "markdown"},
        ))
    return documents


def load_word_files(paths):
    """按段落、表格在文件中的先后顺序读取 Word 正文，每个文件一个 Document。"""
    from docx import Document as WordDocument
    from docx.text.paragraph import Paragraph

    documents = []
    for docx_path in paths:
        document = WordDocument(docx_path)
        blocks = []
        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                if block.text.strip():
                    blocks.append(block.text.strip())
            else:
                # 表格逐行保存单元格关系，避免内容顺序被打乱。
                for row in block.rows:
                    values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(values):
                        blocks.append(" | ".join(values))
        content = "\n\n".join(blocks)
        if not content.strip():
            raise ValueError(f"{docx_path.name} 没有读到正文，请检查文件")
        documents.append(Document(
            page_content=content,
            metadata={"source": docx_path.name, "format": "docx"},
        ))
    return documents


def load_pdf_files(paths):
    """用 PyMuPDF 逐页读取 PDF 文字层，每页一个 Document；扫描页先跳过。"""
    import pymupdf

    documents = []
    empty_pages = []
    for pdf_path in paths:
        with pymupdf.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                content = page.get_text("text", sort=True).strip()
                if not content:
                    empty_pages.append(f"{pdf_path.name} 第 {page_number} 页")
                    continue
                documents.append(Document(
                    page_content=content,
                    metadata={
                        "source": pdf_path.name,
                        "format": "pdf",
                        "page": page_number,
                    },
                ))
    return documents, empty_pages


def load_study_documents():
    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"找不到资料目录：{SOURCE_DIR}")

    markdown_documents = load_markdown_files(MARKDOWN_FILES)
    word_documents = load_word_files(WORD_FILES)
    pdf_documents, empty_pages = load_pdf_files(PDF_FILES)
    documents = markdown_documents + word_documents + pdf_documents

    print("Markdown 文档单元：", len(markdown_documents))
    print("Word 文档单元：", len(word_documents))
    print("PDF 有文字页：", len(pdf_documents))
    print("资料来源：", sorted({doc.metadata["source"] for doc in documents}))
    if empty_pages:
        print("没有文字层、需要 OCR 的页面：", "、".join(empty_pages))
    return documents


def split_documents(documents):
    """把长文档切成适合检索的文本块，保留来源、页码等元数据。"""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # 中文资料词间没有空格，补充中文标点作为切分点。
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = []
    for document in documents:
        pieces = splitter.split_documents([document])
        for number, piece in enumerate(pieces, 1):
            piece.metadata["chunk"] = number
            chunks.append(piece)
    return chunks


def main():
    documents = load_study_documents()
    print("Document 总数：", len(documents))

    chunks = split_documents(documents)
    print(f"\n切分后文本块总数：{len(chunks)}"
          f"（chunk_size={CHUNK_SIZE}，chunk_overlap={CHUNK_OVERLAP}）")
    for source in sorted({chunk.metadata["source"] for chunk in chunks}):
        count = sum(1 for chunk in chunks if chunk.metadata["source"] == source)
        print(f"  {source}：{count} 块")

    for number, chunk in enumerate(chunks[:5], 1):
        print(f"\n文本块 {number}｜来源：{chunk.metadata['source']}"
              f"｜{len(chunk.page_content)} 字符")
        print(chunk.page_content[:200])
    return chunks


if __name__ == "__main__":
    main()
