# 练习 1（基础）：写一条 ChatPromptTemplate | llm | StrOutputParser() 的 LCEL 链。
# 输入一段 Python 报错信息（如 TypeError: 'NoneType' object is not subscriptable），
# 要求模型用初学者能听懂的一句话解释原因，并直接打印返回的纯字符串（验证 type(result) 是 str 而不是 AIMessage）。
import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent / ".env")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是擅长给 Python 初学者讲课的老师，请用初学者能听懂的一句话解释报错原因。"),
        ("human", "请解释这个报错：\n{error_msg}")
    ]
)

error_msg = "TypeError: 'NoneType' object is not subscriptable"

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    timeout=60,
    max_retries=2
)

# ========================== test1 ==========================
chain = prompt | llm | StrOutputParser()
result=chain.invoke({"error_msg" : error_msg})
print("========================== test1 ==========================")
print("返回类型: ", type(result))
print("结果内容：", result)

# ========================== test2 ==========================
raw_chain = prompt | llm
raw_result = raw_chain.invoke({"error_msg" : error_msg})
print("========================== test1 ==========================")
print("返回类型: ", type(raw_result))
print("结果内容：", raw_result)

# 必须手动取出文本内容再处理
print("手动取内容后：", raw_result.content.strip())