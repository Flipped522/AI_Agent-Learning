from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage

parser = StrOutputParser()

# 单独使用：传入 AIMessage，返回纯字符串
msg = AIMessage(content="这是一条AI回复。")
result = parser.invoke(msg)
print(result)         # 输出: 这是一条AI回复。
print(type(result))   # 输出: <class 'str'>

# 在链中使用（典型模式）：
# chain = prompt | llm | StrOutputParser()
# 最后一步自动把 AIMessage → str，使用者拿到的是干净文本