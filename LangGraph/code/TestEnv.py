import sys
from importlib.metadata import version

print("Python：", sys.version.split()[0])
for name in (
    "langgraph",
    "langgraph-checkpoint",
    "langgraph-checkpoint-sqlite",
    "langchain-core",
    "grandalf",
):
    print(name, version(name))

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

print("图与 SQLite 检查点导入成功")