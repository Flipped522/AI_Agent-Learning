import os
from pathlib import Path

from dotenv import load_dotenv

# 以脚本所在目录（RAG_ 项目根目录）为检索目标，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

from langchain_core.documents import Document

SOURCE_DIR = PROJECT_DIR / "data"
PDF_FILES = sorted(SOURCE_DIR.glob("*.pdf"))


def load_pdf_for_index(pdf_path):
    """用 PyMuPDF 直接读取 PDF 每页的文字层；扫描页没有文字，先跳过。"""
    import pymupdf

    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"找不到资料：{pdf_path}")

    documents = []
    empty_pages = []
    with pymupdf.open(pdf_path) as pdf:
        page_count = len(pdf)
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text("text", sort=True).strip()
            if not content:
                empty_pages.append(page_number)
                continue
            documents.append(Document(
                page_content=content,
                metadata={
                    "source": pdf_path.name,
                    "format": "pdf",
                    "page": page_number,
                    "parser": "PyMuPDF",
                },
            ))
    return documents, page_count, empty_pages


def main():
    if not PDF_FILES:
        raise FileNotFoundError(f"找不到资料：{SOURCE_DIR} 下没有 PDF 文件")

    all_documents = []
    for pdf_path in PDF_FILES:
        documents, page_count, empty_pages = load_pdf_for_index(pdf_path)
        all_documents.extend(documents)

        print(f"\n文件：{pdf_path.name}")
        print(f"总页数：{page_count}，有文字页：{len(documents)}，"
              f"无文字页：{len(empty_pages)}")
        if empty_pages:
            pages = "、".join(str(number) for number in empty_pages)
            print(f"第 {pages} 页没有文字层，需要 OCR"
                  "（可交给 3.加载pdf.py 的 MinerU 解析）。")

    print(f"\n共读到 {len(all_documents)} 页有文字的页面，"
          f"{sum(len(doc.page_content) for doc in all_documents)} 个字符。")
    for doc in all_documents[:3]:
        print("\n元数据：", doc.metadata)
        print(doc.page_content[:600])
    return all_documents


if __name__ == "__main__":
    main()
