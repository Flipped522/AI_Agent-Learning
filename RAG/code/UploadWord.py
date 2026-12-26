from pathlib import Path

from langchain_core.documents import Document

# 以脚本所在目录（RAG_ 项目根目录）为检索目标，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent

SOURCE_DIR = PROJECT_DIR / "data"
DOCX_PATH = SOURCE_DIR / "project_apollo_architecture.docx"


def load_word_for_index(docx_path=DOCX_PATH):
    """按段落、表格在文件中的先后顺序读取 Word 正文。"""
    from docx import Document as WordDocument
    from docx.text.paragraph import Paragraph

    docx_path = Path(docx_path)
    if not docx_path.is_file():
        raise FileNotFoundError(f"找不到资料：{docx_path}")

    document = WordDocument(docx_path)
    blocks = []
    paragraph_count = 0
    table_count = 0
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            if block.text.strip():
                paragraph_count += 1
                blocks.append(block.text.strip())
        else:
            table_count += 1
            # 表格逐行保存单元格关系，避免内容顺序被打乱。
            for row in block.rows:
                values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(values):
                    blocks.append(" | ".join(values))

    content = "\n\n".join(blocks)
    if not content.strip():
        raise ValueError(f"{docx_path.name} 没有读到正文，请检查文件")

    return [Document(
        page_content=content,
        metadata={
            "source": docx_path.name,
            "format": "docx",
            "paragraphs": paragraph_count,
            "tables": table_count,
        },
    )]


def main():
    documents = load_word_for_index()
    print(f"文件：{DOCX_PATH.name}")
    print(f"共 {len(documents)} 个 Document，"
          f"{len(documents[0].page_content)} 个字符；"
          f"段落 {documents[0].metadata['paragraphs']} 个，"
          f"表格 {documents[0].metadata['tables']} 个")
    for doc in documents:
        print("元数据：", doc.metadata)
        print(doc.page_content[:800])
        print()


if __name__ == "__main__":
    main()
