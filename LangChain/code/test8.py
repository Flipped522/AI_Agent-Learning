# with_structured_output()（厂商原生强约束，生产首选）
# 场景：客服工单自动分类与路由

# 练习 1：定义一个 SupportTicket 模型，包含：

# category: Literal["物流", "退款", "产品故障", "其他"]

# urgency: int（1~5 分紧急程度）

# needs_human: bool（是否需要转人工）
# 使用 llm.with_structured_output(SupportTicket) 处理输入："我买的耳机左耳没声音了，明天就要出差，急着换货！"，
# 并通过 . 属性直接访问返回对象里的字段（如 ticket.urgency）。
import os
from typing import Literal
from unicodedata import category

from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from openai import BaseModel
from pydantic import Field


load_dotenv(Path(__file__).resolve().parent / ".env")

class SupportTicket(BaseModel):
    category : Literal["物流", "退款", "产品故障", "其他"] = Field(description="工单分类")
    urgency : int = Field(description="紧急程度，紧急程度对应的数字越大，表示越紧急",ge=1, le=5)
    needs_human : bool = Field(description="是否需要转人工")

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.0,
    base_url=os.environ["OPENAI_BASE_URL"] or None,
    api_key=os.environ["OPENAI_API_KEY"]
)

structured_llm = llm.with_structured_output(schema=SupportTicket, method="function_calling")
result = structured_llm.invoke("我买的耳机左耳没声音了，明天就要出差，急着换货！")

print(f"返回类型: {type(result)}")               # <class 'MovieReview'>
print(f"类型: {result.category}")                   # 星际穿越
print(f"紧急程度: {result.urgency}")                # 克里斯托弗·诺兰
print(f"是否人工: {result.needs_human}")                    # 2014
