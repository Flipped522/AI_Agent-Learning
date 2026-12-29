import os

from dotenv import load_dotenv
from pymilvus import MilvusClient

load_dotenv()

client = MilvusClient(
    uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
    token=os.getenv("MILVUS_TOKEN", ""),
)
print("集合列表：", client.list_collections())
client.close()