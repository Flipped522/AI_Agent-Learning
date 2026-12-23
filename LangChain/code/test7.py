# 练习 1（基础）：定义一个 Pydantic 类 ReviewAnalysis
# （包含 sentiment: str 情绪、mentioned_dishes: list[str] 提到的菜品、summary: str 一句话总结），
# 使用 JsonOutputParser(pydantic_object=ReviewAnalysis) 生成格式说明并注入 System Prompt。
# 输入一段外卖差评："酸菜鱼太咸了，不过米饭挺软糯的，配送迟到了20分钟。"，打印解析结果并确认它是一个 Python dict。生成这个代码
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent / ".env")


class ReviewAnalysis(BaseModel):
    sentiment: str = Field(description="评论整体情绪，例如：正面、负面、中性或混合")
    mentioned_dishes: list[str] = Field(description="评论中提到的菜品名称列表")
    summary: str = Field(description="一句话总结评论核心内容")


llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.0,
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    api_key=os.environ["OPENAI_API_KEY"],
    timeout=60,
    max_retries=2,
)

parser = JsonOutputParser(pydantic_object=ReviewAnalysis)

messages = [
    SystemMessage(content=f"请分析用户评论。\n{parser.get_format_instructions()}"),
    HumanMessage(content="酸菜鱼太咸了，不过米饭挺软糯的，配送迟到了20分钟。"),
]

response = llm.invoke(messages)
result = parser.invoke(response)

print("返回类型:", type(result))                 # <class 'dict'>
print("是否为 dict:", isinstance(result, dict))  # True
print("解析结果:", result)
print("情绪:", result["sentiment"])
print("提到菜品:", result["mentioned_dishes"])
print("一句话总结:", result["summary"])