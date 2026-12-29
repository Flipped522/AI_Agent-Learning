import os
import uuid

from dotenv import load_dotenv
from pymilvus import DataType, MilvusClient

load_dotenv()

DENSE_DIM = 1024
TEXT_MAX_BYTES = 8192
COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "vibe_course_rag_ch5")


def get_milvus_client():
    return MilvusClient(
        uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
        token=os.getenv("MILVUS_TOKEN", ""),
    )


def create_collection(client, name):
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("text", DataType.VARCHAR, max_length=TEXT_MAX_BYTES)
    schema.add_field("metadata", DataType.JSON)

    indexes = client.prepare_index_params()
    indexes.add_index(field_name="vector", index_type="HNSW", metric_type="L2",
                      params={"M": 16, "efConstruction": 128})
    indexes.add_index(field_name="sparse_vector",
                      index_type="SPARSE_INVERTED_INDEX", metric_type="IP")
    client.create_collection(name, schema=schema, index_params=indexes)


def main():
    client = get_milvus_client()
    name = COLLECTION_NAME + "_delete_demo_" + uuid.uuid4().hex[:8]
    created = False
    try:
        create_collection(client, name)
        created = True

        # 只演示增删：占位向量不表示真实语义。
        row = {
            "vector": [0.0] * DENSE_DIM,
            "sparse_vector": {27: 1.0},
            "text": "用于删除演示的占位记录。",
            "metadata": {"source": "LangChain.docx", "format": "docx",
                         "demo": "delete-only"},
        }
        inserted = client.insert(name, [row])
        client.flush(name)
        client.load_collection(name)
        entity_id = inserted["ids"][0]

        print("删除前：", list(client.get(
            name, ids=[entity_id],
            output_fields=["id", "text", "metadata"],
            consistency_level="Strong")))

        print("删除结果：", client.delete(name, ids=[entity_id]))
        client.flush(name)

        print("删除后：", list(client.get(
            name, ids=[entity_id],
            output_fields=["id", "text", "metadata"],
            consistency_level="Strong")))
    finally:
        if created:
            client.drop_collection(name)
        client.close()


if __name__ == "__main__":
    main()