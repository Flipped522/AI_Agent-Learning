import os
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

# ============================================================
# 两组件链：prompt | llm（输出类型是 AIMessage）
# ============================================================
prompt = ChatPromptTemplate.from_template("请用{tone}的语气回答：{question}")
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.7,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)

chain_2 = prompt | llm  #先执行左边的东西，把左边东西的输出，自动传给右边东西作为输入
result = chain_2.invoke({"tone": "幽默", "question": "电脑为什么卡了？"})
print(f"两组件链输出类型: {type(result).__name__}")   # AIMessage
print(f"两组件链输出内容: {result.content}\n")

# ============================================================
# 三组件链：prompt | llm | parser（输出类型是 str）
# ============================================================
parser = StrOutputParser()
chain_3 = prompt | llm | parser

result2 = chain_3.invoke({"tone": "严肃", "question": "什么是递归？"})
print(f"三组件链输出类型: {type(result2).__name__}")   # str
print(f"三组件链输出内容: {result2}")