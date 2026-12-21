import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# 以脚本所在目录为准定位 .env，避免从别的目录启动时找不到
load_dotenv(Path(__file__).resolve().parent / ".env")
client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)
result = client.chat.completions.create(
    model=os.environ["OPENAI_MODEL"],
    messages=[{
        "role": "user",
        "content": "面向 Python 初学者解释字典：先给一句定义，再给一个小例子。",
    }],
)
print(result.choices[0].message.content)