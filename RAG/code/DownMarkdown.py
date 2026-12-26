from pathlib import Path

from langchain_core.documents import Document

# 以脚本所在目录（RAG_ 项目根目录）为检索目标，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent
MARKDOWN_PATH = PROJECT_DIR / "data" / "rag_knowledge_base_guide.md"


def load_markdown(markdown_path):
    """直接读取 Markdown 正文，每个文件生成一个 Document。"""
    # utf-8-sig 是为了防止脏字符影响后续结果
    text = markdown_path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
    if not text:
        raise ValueError(f"{markdown_path.name} 没有读到正文，请检查文件")
    return Document(
        page_content=text,
        metadata={"source": markdown_path.name, "format": "markdown"},
    )


def main():
    # 本步只做加载，不做分段；切分从第 5 步开始讲。
    doc = load_markdown(MARKDOWN_PATH)
    # print(f"metadata: {doc.metadata}")
    print(f"文件：{MARKDOWN_PATH.name}")
    print(f"共 {len(doc.page_content)} 个字符")
    print(doc.page_content)


if __name__ == "__main__":
    main()
