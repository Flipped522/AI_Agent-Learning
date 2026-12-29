import hashlib
import math
import os
import time
from functools import lru_cache
from pathlib import Path

from docx import Document as WordDocument
from docx.text.paragraph import Paragraph
from dotenv import load_dotenv
from FlagEmbedding import BGEM3FlagModel
from idna import encode
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import DataType, MilvusClient

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

SOURCE_DIR = PROJECT_DIR / "data"
DOCX_PATH = SOURCE_DIR / "LangChain.docx"
COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "vibe_course_rag_ch5")
BGE_M3_MODEL = os.getenv("BGE_M3_MODEL", "BAAI/bge-m3")
DENSE_DIM = 1024
TEXT_MAX_BYTES = 8192
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
DEMO_QUERY = "为什么需要 LangChain 框架"

if not DOCX_PATH.is_file():
    raise FileNotFoundError(f"找不到资料：{DOCX_PATH}")

_fingerprint = hashlib.sha256()
_fingerprint.update(DOCX_PATH.name.encode("utf-8"))
_fingerprint.update(DOCX_PATH.read_bytes())
CORPUS_FINGERPRINT = _fingerprint.hexdigest()


def get_milvus_client():
    return MilvusClient(
        uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
        token=os.getenv("MILVUS_TOKEN", ""),
    )


def load_langchain_docx(docx_path=DOCX_PATH):
    """按段落、表格在文件中的先后顺序读取 Word 正文。"""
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
        raise ValueError(f"{docx_path.name} 没有读到正文")

    return [Document(
        page_content=content,
        metadata={
            "source": docx_path.name,
            "subject": "LangChain",
            "format": "docx",
            "paragraphs": paragraph_count,
            "tables": table_count,
        },
    )]


def split_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("要求 0 <= chunk_overlap < chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "……", "，", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = [chunk for chunk in splitter.split_documents(documents)
              if chunk.page_content.strip()]
    counters = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        counters[source] = counters.get(source, 0) + 1
        chunk.metadata["chunk_id"] = counters[source]
    return chunks


@lru_cache(maxsize=1)
def get_bge_m3_model(model_name):
    return BGEM3FlagModel(model_name, use_fp16=False, devices=["cpu"])


def encode_texts(model, texts):
    return model.encode(
        texts,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
        max_length=1024,
        batch_size=8,
    )


def clean_dense(raw):
    vector = [float(value) for value in raw]
    if len(vector) != DENSE_DIM or not all(math.isfinite(v) for v in vector):
        raise ValueError("稠密向量维度或数值异常")
    return vector


def clean_sparse(raw):
    vector = {int(key): float(value) for key, value in raw.items()
              if float(value) != 0}
    if not vector or any(key < 0 or not math.isfinite(value)
                         for key, value in vector.items()):
        raise ValueError("稀疏向量坐标或数值异常")
    return vector

def encode_query(model, query):
    """把问题编码成一对稠密/稀疏向量，供两种检索分别使用"""
    encoded = encode_texts(model, [query])
    return (clean_dense(encoded["dense_vecs"][0]),
            clean_sparse(encoded["lexical_weights"][0]))

def prepare_rows(chunks, encoded):
    dense_vectors = encoded["dense_vecs"]
    sparse_vectors = encoded["lexical_weights"]
    if len(chunks) != len(dense_vectors) or len(chunks) != len(sparse_vectors):
        raise ValueError("文本块与向量数量不一致")

    rows = []
    for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors):
        if len(chunk.page_content.encode("utf-8")) > TEXT_MAX_BYTES:
            raise ValueError("正文超过数据库字段的 UTF-8 字节上限")
        rows.append({
            "vector": clean_dense(dense),
            "sparse_vector": clean_sparse(sparse),
            "text": chunk.page_content,
            "metadata": {
                **chunk.metadata,
                "embedding_model": BGE_M3_MODEL,
                "corpus_fingerprint": CORPUS_FINGERPRINT,
            },
        })
    return rows


def create_collection(client, name=COLLECTION_NAME):
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("text", DataType.VARCHAR, max_length=TEXT_MAX_BYTES)
    schema.add_field("metadata", DataType.JSON)

    indexes = client.prepare_index_params()
    indexes.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="L2",
        params={"M": 16, "efConstruction": 128},
    )
    indexes.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
    )
    client.create_collection(name, schema=schema, index_params=indexes)
    print("集合已创建：", name)


def collection_field_names(client, name):
    description = client.describe_collection(name)
    return {field["name"] for field in description["fields"]}


def ensure_learning_index(client, name=COLLECTION_NAME):
    """集合不存在就建；已存在则核对结构和资料版本后复用。

    返回 True 表示已有可用索引，本次无需重新入库。
    """
    if not client.has_collection(name):
        create_collection(client, name)
        return False

    fields = collection_field_names(client, name)
    required = {"id", "vector", "sparse_vector", "text", "metadata"}
    if not required.issubset(fields):
        raise RuntimeError(
            f"集合 {name} 的字段为 {sorted(fields)}，不是本章的五字段结构。"
            f"请删除该集合，或设置新的 MILVUS_COLLECTION。"
        )

    client.load_collection(name)
    stored = client.query(
        name,
        filter="id >= 0",
        output_fields=["metadata"],
        limit=1,
        consistency_level="Strong",
    )
    if not stored:
        # 结构正确但集合为空，继续走入库流程。
        return False

    metadata = stored[0].get("metadata") or {}
    if (metadata.get("embedding_model") != BGE_M3_MODEL or
            metadata.get("corpus_fingerprint") != CORPUS_FINGERPRINT):
        raise RuntimeError(
            "现有集合的模型或资料版本与本章不一致。"
            "请设置新的 MILVUS_COLLECTION，或先删除该集合。"
        )

    print("复用已有索引：", name,
          "条数：", client.get_collection_stats(name)["row_count"])
    return True

def dense_search(client, model, query, limit=3, name=COLLECTION_NAME):
    dense, _ = encode_query(model, query)
    return client.search(
        name,
        data=[dense],
        anns_field="vector",
        limit=limit,
        search_params={"metric_type": "L2", "params": {"ef": 64}},
        output_fields=["text", "metadata"],
        consistency_level="Strong",
    )


def sparse_search(client, model, query, limit=3, name=COLLECTION_NAME):
    _, sparse = encode_query(model, query)
    return client.search(
        name,
        data=[sparse],
        anns_field="sparse_vector",
        limit=limit,
        search_params={"metric_type": "IP", "params": {}},
        output_fields=["text", "metadata"],
        consistency_level="Strong",
    )


def show_hits(title, results, max_chars=120):
    print("\n" + title)
    hits = results[0] if results else []
    for rank, hit in enumerate(hits, 1):
        entity = hit.get("entity", {})
        text = entity.get("text", "").replace("\n", " ")
        metadata = entity.get("metadata", {})
        print(f"排名 {rank} | 主键 {hit['id']} | 分数/距离 {hit['distance']:.4f}")
        print(f"正文：{text[:max_chars]}")
        print(f"来源：{metadata.get('source')} | 块号：{metadata.get('chunk_id')}")

def main():
    client = get_milvus_client()
    try:
        if not ensure_learning_index(client):

            documents = load_langchain_docx()
            chunks = split_documents(documents)
            print(f"文件：{DOCX_PATH.name}，字符 {len(documents[0].page_content)}，"
                f"切块 {len(chunks)}")

            model = get_bge_m3_model(BGE_M3_MODEL)
            print("嵌入模型：", BGE_M3_MODEL)
            print(f"正在编码 {len(chunks)} 个切块……")
            started = time.time()
            encoded = encode_texts(model, [chunk.page_content for chunk in chunks])
            print(f"编码完成，用时 {time.time() - started:.1f} 秒")

            rows = prepare_rows(chunks, encoded)
            if not rows:
                raise ValueError("没有可入库的正文")

            result = client.insert(COLLECTION_NAME, rows)
            client.flush(COLLECTION_NAME)
            client.load_collection(COLLECTION_NAME)
            print("写入条数：", result["insert_count"])
            print("集合统计：", client.get_collection_stats(COLLECTION_NAME))

        model = get_bge_m3_model(BGE_M3_MODEL)
        print("\n查询：", DEMO_QUERY)
        show_hits("稠密检索（向量语义）", dense_search(client, model, DEMO_QUERY))
        show_hits("稀疏检索（向量语义）", sparse_search(client, model, DEMO_QUERY))

    finally:
        client.close()


if __name__ == "__main__":
    main()