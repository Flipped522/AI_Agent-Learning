import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# ============================================================
# 三个不同组件，都支持 .invoke()
# ============================================================

# ① Prompt 模板是 Runnable —— .invoke(变量字典) → PromptValue
prompt = PromptTemplate.from_template("讲一个关于{topic}的笑话")
prompt_result = prompt.invoke({"topic": "程序员"})
print(f"Prompt 是 Runnable，输出类型: {type(prompt_result).__name__}")  # PromptValue

# ② LLM 是 Runnable —— .invoke(字符串) → AIMessage
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)
llm_result = llm.invoke("你好，请用一句话介绍你自己。")
print(f"LLM 是 Runnable，输出类型: {type(llm_result).__name__}")       # AIMessage

# ③ 解析器是 Runnable —— .invoke(AIMessage) → str
parser = StrOutputParser()
parser_result = parser.invoke(llm_result)
print(f"Parser 是 Runnable，输出类型: {type(parser_result).__name__}") # str