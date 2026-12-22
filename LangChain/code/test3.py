# 场景任务：用 ChatPromptTemplate.from_messages() 搭建一个面向聊天模型的代码审查模板：
# system 角色：使用 SystemMessage 对象，设定固定人设——"你是一名资深C++后端工程师，专注内存安全、性能瓶颈和代码规范，请直接指出问题并给出修改建议。"
# human 角色：使用元组形式，包含动态变量 {language} 和 {code_snippet}，例如 "语言：{language}\n待审查代码：\n{code_snippet}"。
# 调用 .invoke() 传入一段测试代码，打印返回的消息列表，检查 SystemMessage 和 HumanMessage 的结构。
# 考察点：ChatPromptTemplate 生成带角色消息列表，以及“固定内容用 Message 对象 + 动态内容用元组”的混用写法。
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一名{role}，专注内存安全、性能瓶颈和代码规范，请直接指出问题并给出修改建议。"),
        ("human", "语言：{language}\n待审查代码：\n{code_snippet}")
    ]
)

messages = chat_prompt.invoke(
    {
        "role": "资深C++后端工程师",
        "language" : "C++",
        "code_snippet" : 'cout << "hello world" << endl'
    }
)

for msg in messages.messages:
    print(f"[{type(msg).__name__}] {msg.content}")