from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# ============================================================
# 经典场景：保留原始数据 + 同时计算新字段
# ============================================================
chain = RunnableParallel({
    "raw_data": RunnablePassthrough(),              # 完整输入，原样保留
    "text_length": lambda x: len(x["text"]),        # 同时计算长度
    "is_long": lambda x: len(x["text"]) > 20,       # 同时判断是否够长
})

result = chain.invoke({"text": "LangChain is a framework for building LLM applications."})
print(result)
# 输出: {
#   'raw_data': {'text': 'LangChain is a framework for building LLM applications.'},
#   'text_length': 55,
#   'is_long': True
# }
# 原始数据和新计算结果都在一个字典里