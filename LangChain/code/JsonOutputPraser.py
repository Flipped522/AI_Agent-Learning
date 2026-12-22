import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

# ---------- Step 1: 用 Pydantic 定义你想要的输出结构 ----------
class PrimeInfo(BaseModel):
    prime: list[int] = Field(description="素数列表")
    count: list[int] = Field(description="每个素数对应的「小于它的素数个数」")

# ---------- Step 2: 创建解析器 ----------
json_parser = JsonOutputParser(pydantic_object=PrimeInfo)

# ---------- Step 3: 获取格式说明文字（这是自动生成的！）----------
format_instructions = json_parser.get_format_instructions()
print("======= 模型看到的格式说明 =======")
print(format_instructions)
# 这段文字大概是："输出一个JSON，格式为 {"prime": [...], "count": [...]}"
print("==================================\n")

# ---------- Step 4: 把格式说明放进 System Prompt 发给 LLM ----------
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.0,                              # temperature=0 使输出更确定
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    api_key=os.environ["OPENAI_API_KEY"],
)

response = llm.invoke([
    ("system", format_instructions),              # ← 格式说明就是 System Prompt！
    ("human", "任意生成5个 1000~100000 之间的素数，并标出每个素数前面有多少个素数。")
])

print("======= 模型原始输出（一段 JSON 文本）=======")
print(response.content)
print()

# ---------- Step 5: 解析 JSON 文本 → Python dict ----------
parsed = json_parser.invoke(response)
print(f"解析后的 Python 类型: {type(parsed)}")  # <class 'dict'>
print(f"解析后的数据: {parsed}")
# 现在 parsed 是一个字典，用 parsed["prime"][0] 就能取到第一个素数