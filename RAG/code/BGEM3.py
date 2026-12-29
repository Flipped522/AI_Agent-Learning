import os

from dotenv import load_dotenv
from FlagEmbedding import BGEM3FlagModel

load_dotenv()

model = BGEM3FlagModel(
    os.getenv("BGE_M3_MODEL", "BAAI/bge-m3"),
    use_fp16=False,
    devices=["cpu"],
)

encoded = model.encode(
    ["LangChain 是用于开发大语言模型应用的开源框架，它把访问模型、组织提示词、处理结果和连接步骤抽象为可复用组件。"],
    return_dense=True,
    return_sparse=True,
    return_colbert_vecs=False,
    max_length=1024,
    batch_size=1,
)

print("稠密维度：", len(encoded["dense_vecs"][0]))
print("稠密前五项：", [round(float(x), 4) for x in encoded["dense_vecs"][0][:5]])
print("稀疏非零项：", len(encoded["lexical_weights"][0]))

tokens = model.convert_id_to_token(encoded["lexical_weights"])
if isinstance(tokens, list):
    tokens = tokens[0]
print("部分 token：", [(token, round(float(weight), 4))
                      for token, weight in list(tokens.items())[:8]])