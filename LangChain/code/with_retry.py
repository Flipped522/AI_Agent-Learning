import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)
prompt = ChatPromptTemplate.from_template("翻译成英文：{text}")

# .with_retry(stop_after_attempt=3)：失败自动重试，最多3次
chain_with_retry = prompt | llm.with_retry(stop_after_attempt=3) | StrOutputParser()

result = chain_with_retry.invoke({"text": "人工智能正在改变世界"})
print(result)