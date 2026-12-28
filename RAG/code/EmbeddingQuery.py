import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_core.documents import Document

# 以脚本所在目录（RAG_ 项目根目录）为基准，避免从别的目录启动时找不到资料。
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

SOURCE_DIR = PROJECT_DIR / "data"
DOCX_PATH = SOURCE_DIR / "project_apollo_architecture.docx"
# 模型已随项目放在 .models 下，首次运行不再联网下载。
MODEL_DIR = PROJECT_DIR / ".models" / "bge-base-zh-v1.5"

COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "vibe_course_rag")
BGE_M3_MODEL = os.getenv("BGE_M3_MODEL", "BAAI/bge-m3")
DENSE_DIM = 1024
TEXT_MAX_BYTES = 8192


def load_word_for_index(docx_path=DOCX_PATH):
    """按段落、表格在文件中的先后顺序读取 Word 正文，整篇生成一个 Document。"""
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


def split_documents(documents, chunk_size=400, chunk_overlap=50):
    """BGE 模型单次最多处理 512 个 token，先切块再嵌入，避免长文被截断。"""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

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


def get_embed_model():
    """优先加载项目内的本地模型，不联网；可用环境变量 BGE_BASE_MODEL 覆盖。"""
    from langchain_huggingface import HuggingFaceEmbeddings

    custom_model = os.getenv("BGE_BASE_MODEL")
    if custom_model:
        model_name = custom_model
    else:
        if not MODEL_DIR.is_dir():
            raise FileNotFoundError(
                f"找不到本地嵌入模型：{MODEL_DIR}，请把模型放回该目录，"
                f"或设置 BGE_BASE_MODEL 指向其他模型"
            )
        model_name = str(MODEL_DIR)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def embedding_demo():
    documents = load_word_for_index()
    chunks = split_documents(documents)
    print(f"文件：{DOCX_PATH.name}")
    print(f"正文字符：{len(documents[0].page_content)}，"
          f"段落 {documents[0].metadata['paragraphs']} 个，"
          f"表格 {documents[0].metadata['tables']} 个")
    print("切块数量：", len(chunks))

    embed_model = get_embed_model()
    print("嵌入模型：", os.getenv("BGE_BASE_MODEL") or MODEL_DIR)
    print("正在编码全部切块，请稍候……")
    document_results = embed_model.embed_documents(
        [chunk.page_content for chunk in chunks]
    )
    query_result = embed_model.embed_query("LangChain 是什么？")

    print("查询向量维度：", len(query_result))
    print("查询前五个数：", query_result[:5])
    print("文档向量数量：", len(document_results))
    print("文档向量维度：", len(document_results[0]))
    for chunk in chunks[:3]:
        print(f"\n[块 {chunk.metadata['chunk_id']}] {chunk.page_content}")
    return embed_model


def main():
    embedding_demo()


if __name__ == "__main__":
    main()
