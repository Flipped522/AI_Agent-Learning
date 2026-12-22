from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# ============================================================
# 用元组形式构建聊天模板（最推荐）
# 每个元组 = (角色标识字符串, 内容模板字符串)
# ============================================================
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，回答风格{style}。"),   # 第一条：系统设定
    ("human", "请回答关于{topic}的问题"),               # 第二条：用户第一句话
    ("human", "{question}")                             # 第三条：用户具体问题
])

# 调用：和 PromptTemplate 一样，传变量字典
messages = chat_prompt.invoke({
    "role": "资深Python工程师",
    "style": "简洁直接",
    "topic": "Python异步编程",
    "question": "asyncio 和 threading 有什么区别？"
})

# 遍历输出，看看生成了什么
for msg in messages.messages:
    print(f"[{type(msg).__name__}] {msg.content}")

chat_prompt2 = ChatPromptTemplate.from_messages([
    SystemMessage(content="你是一个有用的AI助手。"),          # 纯固定 → Message 对象
    HumanMessage(content="你好！"),                            # 纯固定 → Message 对象
    AIMessage(content="你好！有什么可以帮你的？"),              # 纯固定 → Message 对象
    ("human", "请用{lang}介绍一下{framework}。")              # 含变量 → 元组
])

messages2 = chat_prompt2.invoke({"lang": "中文", "framework": "LangChain"})
for msg in messages2.messages:
    print(f"[{type(msg).__name__}] {msg.content}")