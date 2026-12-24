import os
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)
prompt = ChatPromptTemplate.from_template("用一句话介绍：{topic}")
chain = prompt | llm | StrOutputParser()

# ===== 1. invoke —— 单次调用 =====
result = chain.invoke({"topic": "LangChain"})
print(f"单次调用: {result}\n")  #程序会卡在这里等 AI 返回

# ===== 2. batch —— 批量并发调用 =====
# 传一个列表，LangChain 自动并发处理所有输入
topics = ["Python", "JavaScript", "Golang", "Rust", "TypeScript"]
#[{"topic": "Python"}, {"topic": "JavaScript"}, {"topic": "Golang"}, {"topic": "Rust"}, {"topic": "TypeScript"}]
results = chain.batch([{"topic": t} for t in topics])
print(f"批量并发调用: {results}\n")
for topic, res in zip(topics, results):
    print(f"{topic}: {res}\n")

# ===== 3. stream —— 流式输出（打字机效果）=====
print("流式输出: ", end="", flush=True)
for chunk in chain.stream({"topic": "人工智能"}):
    print(chunk, end="", flush=True)   # 一个 token 一个 token 地打印
print()  # 最后的换行