import os

from dotenv import load_dotenv
from pymilvus import DataType, MilvusClient

load_dotenv()

COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "vibe_course_rag_ch5")
DEMO_NAME = COLLECTION_NAME + "_schema_demo"
DENSE_DIM = 1024
TEXT_MAX_BYTES = 8192

client = MilvusClient(
    uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
    token=os.getenv("MILVUS_TOKEN", ""),
)

if client.has_collection(DEMO_NAME):
    print("复用已有结构：", DEMO_NAME)
else:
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
    client.create_collection(DEMO_NAME, schema=schema, index_params=indexes)
    print("已创建：", DEMO_NAME)

print(client.describe_collection(DEMO_NAME))
client.close()