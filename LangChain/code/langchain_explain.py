import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 以脚本所在目录为准定位 .env，避免从别的目录启动时找不到
load_dotenv(Path(__file__).resolve().parent / ".env")
model = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    timeout=60,
    max_retries=2,
)
reply = model.invoke(
    "面向 Python 初学者解释字典：先给一句定义，再给一个小例子。"
)
print("返回类型：", type(reply).__name__)
print("文字内容：", reply.text)
