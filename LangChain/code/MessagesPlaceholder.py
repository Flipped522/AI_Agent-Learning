from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# ============================================================
# 定义模板：系统消息 + 历史记录插槽 + 当前用户输入
# ============================================================
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个对话助手。"),
    MessagesPlaceholder(variable_name="history"),   # ← 插槽！运行时会被替换成真实的历史消息
    ("human", "{input}")
])

# ============================================================
# 调用：传一个消息列表给 history
# ============================================================
messages = prompt.invoke({
    "history": [
        HumanMessage(content="什么是Python？"),
        AIMessage(content="Python是一种解释型、通用的高级编程语言。"),
        HumanMessage(content="它适合做什么？"),
        AIMessage(content="Python适合Web开发、数据分析、AI/ML等领域。"),
    ],
    "input": "那我想学AI，应该从哪里开始？"
})

for msg in messages.messages:
    prefix = "[SYS]" if type(msg).__name__ == "SystemMessage" else \
             "[HUM]" if type(msg).__name__ == "HumanMessage" else \
             "[AI ]" if type(msg).__name__ == "AIMessage" else "  "
    print(f"{prefix} [{type(msg).__name__}] {msg.content}")