# MessagesPlaceholder（对话历史插槽）—— 报错排查多轮对话
# 场景任务：做一个能记住前文报错信息的技术排查助手：
# 在 ChatPromptTemplate.from_messages() 中按顺序放入：
# system："你是Linux与Docker运维排障助手，回答给出可执行命令。"
# MessagesPlaceholder(variable_name="chat_history")
# human："{user_query}"
# 第一轮调用：没有历史记录，传 chat_history=[] 和 user_query="执行 docker run 报容器名冲突怎么办？"。
# 第二轮调用：把第一轮的 HumanMessage 和模拟的 AIMessage("可以先运行 docker rm -f 容器名 删除旧容器后再启动。") 放进 chat_history，再传 user_query="如果我想保留旧容器只改新容器名呢？"，验证历史消息是否插在了中间。
# 进阶要求（选做）：把 MessagesPlaceholder(variable_name="chat_history") 改成元组简写 ("placeholder", "{chat_history}")。

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是Linux与Docker运维排障助手，回答给出可执行命令。"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{user_query}")
    ]
)

messages1 = prompt.invoke(
    {
        "chat_history" : [],
        "user_query" :  "执行 docker run 报容器名冲突怎么办？"
    }
)

print("第一轮",messages1)

messages2 = prompt.invoke({
    "chat_history" : [
        HumanMessage(content="执行 docker run 报容器名冲突怎么办？"),
        AIMessage(content="可以先运行 docker rm -f 容器名 删除旧容器后再启动。")
    ],
    "user_query" : "如果我想保留旧容器只改新容器名呢？"
})
print("第二轮", messages2)
